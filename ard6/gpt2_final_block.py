"""Adapt the final block and LayerNorm while keeping earlier GPT-2 stages fixed."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch as t
from torch.nn import functional as F
from transformers import AutoTokenizer, GPT2LMHeadModel

from .gpt2_distill import attach_adapters, execute, fold_adapters, score, windows
from .gpt2_pilot import PROMPTS, decode, paired_stage
from .gpt2_rollout import rollouts


@t.no_grad()
def block_input(model, tokens):
    captured = []
    handle = model.transformer.h[-1].register_forward_pre_hook(
        lambda _module, args: captured.append(args[0])
    )
    try:
        model.transformer(tokens, use_cache=False)
    finally:
        handle.remove()
    return captured[0]


def adapt(model, train, ref, val, val_ref, seed):
    block = model.transformer.h[-1]

    def forward(x):
        return model.lm_head(model.transformer.ln_f(execute(block, x)))

    attached = attach_adapters([block], True, rank=16)
    model.transformer.ln_f.requires_grad_(True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = t.optim.AdamW(params, lr=0.003, weight_decay=0)
    rng = t.Generator().manual_seed(seed)
    best = None
    history = []
    for step in range(33):
        if step % 4 == 0:
            with t.no_grad():
                out = forward(val)
                kl = float(
                    F.kl_div(
                        out.log_softmax(-1), val_ref.softmax(-1), reduction="batchmean"
                    )
                    / val.shape[1]
                )
                agree = float((out.argmax(-1) == val_ref.argmax(-1)).float().mean())
            history.append(dict(step=step, kl=kl, agreement=agree))
            if best is None or kl < best[0]:
                best = (kl, step, [p.detach().clone() for p in params])
        if step < 32:
            ix = t.randint(len(train), (4,), generator=rng)
            out = forward(train[ix])
            loss = F.cross_entropy(out.flatten(0, 1), ref[ix].softmax(-1).flatten(0, 1))
            opt.zero_grad()
            loss.backward()
            opt.step()
    with t.no_grad():
        for p, value in zip(params, best[2], strict=True):
            p.copy_(value)
        expected = forward(val[:2])
        fold_adapters(attached)
        t.testing.assert_close(expected, forward(val[:2]), atol=3e-4, rtol=3e-5)
    return dict(
        selected_step=best[1],
        validation=history,
        trainable_parameters=sum(p.numel() for p in params),
    )


def run(source, corpus, weights, output, seed, save, student_rollout=False):
    tok = AutoTokenizer.from_pretrained(source, local_files_only=True)
    teacher = (
        GPT2LMHeadModel.from_pretrained(
            source, local_files_only=True, attn_implementation="eager"
        )
        .eval()
        .requires_grad_(False)
    )
    model = paired_stage(teacher, True, 6, anchored=True).eval().requires_grad_(False)
    model.load_state_dict(t.load(weights, weights_only=True))
    train, val, test = [
        windows(corpus, tok, name, seed + i * 10000, count)
        for i, (name, count) in enumerate(
            (("train", 32), ("validation", 8), ("test", 24))
        )
    ]
    fit_tokens = rollouts(model, train).clone() if student_rollout else train
    x, vx = (block_input(model, r[:, :-1]) for r in (fit_tokens, val))
    with t.no_grad():
        ref, val_ref, test_ref = (
            teacher(r[:, :-1], use_cache=False).logits for r in (fit_tokens, val, test)
        )
        probe = model.lm_head(
            model.transformer.ln_f(execute(model.transformer.h[-1], vx))
        )
        t.testing.assert_close(
            probe, model(val[:, :-1], use_cache=False).logits, atol=2e-4, rtol=2e-5
        )
    t.manual_seed(seed + 5000)
    start = perf_counter()
    training = adapt(model, x, ref, vx, val_ref, seed)
    seconds = perf_counter() - start
    results = score(model, test_ref, test)
    generation = []
    for group in PROMPTS:
        ids = tok(group[0], return_tensors="pt").input_ids
        expected = decode(teacher, ids, 6)[0]
        made, error, agree, cache_bytes, _ = decode(model, ids, 6)
        prefix = next((i for i, (a, b) in enumerate(zip(made, expected)) if a != b), 6)
        generation.append(
            dict(
                tokens=made,
                teacher_tokens=expected,
                prefix=prefix,
                cache_error=error,
                cache_matches=agree,
                cache_bytes=cache_bytes,
            )
        )
    if save is not None:
        save.parent.mkdir(parents=True, exist_ok=True)
        t.save(model.state_dict(), save)
    with weights.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    hashes = {
        name: hashlib.sha256(part.numpy().tobytes()).hexdigest()
        for name, part in (("train", train), ("validation", val), ("test", test))
    }
    if student_rollout:
        training["rollout_train_hash"] = hashlib.sha256(
            fit_tokens.numpy().tobytes()
        ).hexdigest()
        training["changed_input_tokens"] = int(
            (fit_tokens[:, :-1] != train[:, :-1]).sum()
        )
    (output / f"{seed}.json").write_text(
        json.dumps(
            dict(
                seed=seed,
                checkpoint=digest,
                training=training,
                metrics=results,
                generation=generation,
                seconds=seconds,
                window_hashes=hashes,
            ),
            indent=2,
        )
        + chr(10)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("source", "corpus", "weights", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--student-rollout", action="store_true")
    args = parser.parse_args()
    t.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / f"{args.seed}.json").exists():
        parser.error("seed already recorded")
    run(
        args.source,
        args.corpus,
        args.weights,
        args.output,
        args.seed,
        args.save,
        args.student_rollout,
    )
