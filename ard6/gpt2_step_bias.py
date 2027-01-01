"""Compare equal-size residual corrections in a frozen recurrent GPT-2."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch as t
from torch.nn import functional as F
from transformers import AutoTokenizer, GPT2LMHeadModel

from .gpt2_distill import score, windows
from .gpt2_pilot import PROMPTS, decode, paired_stage


def add_biases(model, alternating, input_dependent=False):
    weights = model.transformer.h
    model.step_bias = t.nn.Parameter(t.zeros(2, model.config.n_embd))

    def add(group, sign):
        # The MLP output is added to the residual by GPT2Block.
        def hook(_module, _args, output):
            bias = model.step_bias[group]
            if input_dependent:
                bias = bias * _args[0].tanh()
            return output + (bias if sign == 1 else -bias)

        return hook

    for group, start in enumerate((1, 3)):
        assert {id(p) for p in weights[start].parameters()} == {
            id(p) for p in weights[start + 1].parameters()
        }
        weights[start].mlp.register_forward_hook(add(group, 1))
        weights[start + 1].mlp.register_forward_hook(
            add(group, -1 if alternating else 1)
        )
    return model.step_bias


def fit(model, bias, train, val, targets, seed):
    opt = t.optim.AdamW([bias], lr=0.03, weight_decay=0)
    rng = t.Generator().manual_seed(seed)
    val_prob = targets[1].softmax(-1)
    history = []
    best = None
    for step in range(17):
        if step % 4 == 0:
            with t.no_grad():
                logits = model(val[:, :-1], use_cache=False).logits
                kl = float(
                    F.kl_div(logits.log_softmax(-1), val_prob, reduction="batchmean")
                    / logits.shape[1]
                )
            history.append(dict(step=step, kl=kl))
            if best is None or kl < best[0]:
                best = (kl, step, bias.detach().clone())
        if step < 16:
            idx = t.randint(len(train), (2,), generator=rng)
            logits = model(train[idx, :-1], use_cache=False).logits
            loss = F.cross_entropy(
                logits.flatten(0, 1), targets[0][idx].softmax(-1).flatten(0, 1)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    with t.no_grad():
        bias.copy_(best[2])
    return dict(
        selected_step=best[1],
        validation=history,
        trainable_parameters=bias.numel(),
        bias=bias.detach().tolist(),
    )


def run(source, corpus, weights, output, seed, input_dependent=False):
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    teacher = (
        GPT2LMHeadModel.from_pretrained(
            source, local_files_only=True, attn_implementation="eager"
        )
        .eval()
        .requires_grad_(False)
    )
    model = paired_stage(teacher, True, 6, anchored=True).eval().requires_grad_(False)
    state = t.load(weights, weights_only=True)
    model.load_state_dict(state)
    train, val, test = [
        windows(corpus, tokenizer, name, seed + i * 10000, count)
        for i, (name, count) in enumerate(
            (("train", 32), ("validation", 8), ("test", 24))
        )
    ]
    with t.no_grad():
        targets = [
            teacher(r[:, :-1], use_cache=False).logits for r in (train, val, test)
        ]
        before = model(val[:2, :-1], use_cache=False).logits
    prompts = [tokenizer(group[0], return_tensors="pt").input_ids for group in PROMPTS]
    expected = [decode(teacher, p, 6)[0] for p in prompts]
    results = {}
    modes = ("modulated",) if input_dependent else ("baseline", "shared", "alternating")
    for name in modes:
        training = None
        seconds = 0
        if name != "baseline":
            model = (
                paired_stage(teacher, True, 6, anchored=True)
                .eval()
                .requires_grad_(False)
            )
            model.load_state_dict(state)
            bias = add_biases(model, name == "alternating", name == "modulated")
            with t.no_grad():
                t.testing.assert_close(
                    model(val[:2, :-1], use_cache=False).logits, before, atol=0, rtol=0
                )
            start = perf_counter()
            training = fit(model, bias, train, val, targets, seed)
            seconds = perf_counter() - start
            assert all(
                t.equal(value, model.state_dict()[key]) for key, value in state.items()
            )
        generation = []
        for prompt, ref in zip(prompts, expected, strict=True):
            got, err, agree, cache_bytes, _ = decode(model, prompt, 6)
            generation.append(
                dict(
                    tokens=got,
                    teacher_tokens=ref,
                    prefix=next(
                        (
                            i
                            for i, (a, b) in enumerate(zip(got, ref, strict=True))
                            if a != b
                        ),
                        6,
                    ),
                    cache_error=err,
                    cache_matches=agree,
                    cache_bytes=cache_bytes,
                )
            )
        results[name] = dict(
            training=training,
            metrics=score(model, targets[2], test),
            generation=generation,
            seconds=seconds,
        )
    with weights.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    hashes = {
        name: hashlib.sha256(part.numpy().tobytes()).hexdigest()
        for name, part in zip(("train", "val", "test"), (train, val, test), strict=True)
    }
    (output / f"{seed}.json").write_text(
        json.dumps(
            dict(seed=seed, checkpoint=digest, window_hashes=hashes, results=results),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("source", "corpus", "weights", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("--input-dependent", action="store_true")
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
        args.input_dependent,
    )
