"""Add end-to-end logit distillation to the locally fitted GPT-2 students."""

import argparse
import copy
import json
from pathlib import Path
from time import perf_counter

import torch as t
from torch.nn import functional as F
from transformers import AutoTokenizer, GPT2LMHeadModel

from .gpt2_distill import Adapter, fit_pair, score, teacher_states, windows
from .gpt2_pilot import PROMPTS, decode, six_stage


def train_logits(
    model,
    train_tokens,
    train_target,
    val_tokens,
    val_target,
    shared,
    seed,
    steps,
    hard=False,
    offset=0,
):
    """Train new factors over actual student trajectories, then fuse for inference."""
    adapters = []
    for group in range((len(model.transformer.h) - 2 * offset) // 2):
        first, second = model.transformer.h[offset + 2 * group : offset + 2 * group + 2]
        for left, right, projections in (
            (first.attn, second.attn, ("c_attn", "c_proj")),
            (first.mlp, second.mlp, ("c_fc", "c_proj")),
        ):
            for name in projections:
                a = Adapter(getattr(left, name))
                b = a if shared else Adapter(getattr(right, name))
                if not shared:
                    with t.no_grad():
                        b.left.copy_(a.left)
                setattr(left, name, a)
                setattr(right, name, b)
                adapters.append((left, right, name, a, b))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = t.optim.AdamW(params, lr=0.001)
    generator = t.Generator().manual_seed(seed + 10000)
    val_prob = (val_target / 2).softmax(-1)
    target_prob = (train_target / 2).softmax(-1)
    best = None
    history = []
    for step in range(steps + 1):
        if step % 4 == 0 or step == steps:
            with t.no_grad():
                logits = model(val_tokens, use_cache=False).logits
                loss = float(
                    F.kl_div(
                        (logits / 2).log_softmax(-1), val_prob, reduction="batchmean"
                    )
                    / val_tokens.shape[1]
                )
                agreement = float(
                    (logits.argmax(-1) == val_target.argmax(-1)).float().mean()
                )
                history.append(
                    dict(step=step, kl_temperature_2=loss, agreement=agreement)
                )
                if best is None or loss < best[0]:
                    best = (loss, step, [p.detach().clone() for p in params])
        if step < steps:
            ix = t.randint(len(train_tokens), (2,), generator=generator)
            out = model(train_tokens[ix], use_cache=False).logits
            loss = 4 * F.cross_entropy(
                (out / 2).flatten(0, 1), target_prob[ix].flatten(0, 1)
            )
            if hard:
                loss = 0.5 * loss + 0.5 * F.cross_entropy(
                    out.flatten(0, 1), train_target[ix].argmax(-1).flatten()
                )
            opt.zero_grad()
            loss.backward()
            opt.step()
    with t.no_grad():
        for p, target in zip(params, best[2]):
            p.copy_(target)
        before = model(val_tokens[:2], use_cache=False).logits
        for left, right, name, a, b in adapters:
            setattr(left, name, a.fold())
            if not shared:
                b.fold()
            setattr(right, name, b.original)
        after = model(val_tokens[:2], use_cache=False).logits
        t.testing.assert_close(before, after, atol=3e-4, rtol=3e-5)
    return dict(
        selected_step=best[1],
        validation=history,
        trainable_parameters=sum(p.numel() for p in params),
    )


def run(source, corpus, seed, output, steps, save_weights):
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    teacher = (
        GPT2LMHeadModel.from_pretrained(
            source, local_files_only=True, attn_implementation="eager"
        )
        .eval()
        .requires_grad_(False)
    )
    training, validation, test = [
        windows(corpus, tokenizer, name, seed + i * 10000, count)
        for i, (name, count) in enumerate(
            (("train", 32), ("validation", 8), ("test", 24))
        )
    ]
    cache = (
        teacher_states(teacher, training[:, :-1]),
        teacher_states(teacher, validation[:, :-1]),
    )
    with t.no_grad():
        targets = [
            teacher(x[:, :-1], use_cache=False).logits
            for x in (training, validation, test)
        ]
    prompts = [tokenizer(group[0], return_tensors="pt").input_ids for group in PROMPTS]
    expected = [decode(teacher, p, 8) for p in prompts]
    result = {}
    for shared in (False, True):
        name = "shared" if shared else "untied"
        model = six_stage(teacher, True)
        if not shared:
            for j in (1, 3, 5):
                model.transformer.h[j] = copy.deepcopy(model.transformer.h[j])
        model.eval().requires_grad_(False)
        for group in range(3):
            t.manual_seed(seed + group)
            fit_pair(model, group, *cache, shared, seed, 24)
        local = score(model, targets[2], test)
        t.manual_seed(seed + 5000)
        start = perf_counter()
        report = train_logits(
            model,
            training[:, :-1],
            targets[0],
            validation[:, :-1],
            targets[1],
            shared,
            seed,
            steps,
        )
        seconds = perf_counter() - start
        tuned = score(model, targets[2], test)
        samples = []
        for prompt, reference in zip(prompts, expected):
            tokens, error, agree, bytes_, _ = decode(model, prompt, 8)
            prefix = next(
                (k for k, (a, b) in enumerate(zip(tokens, reference[0])) if a != b), 8
            )
            samples.append(
                dict(
                    tokens=tokens,
                    teacher_tokens=reference[0],
                    prefix=prefix,
                    cache_error=error,
                    cache_agreement=agree,
                    cache_bytes=bytes_,
                )
            )
        result[name] = dict(
            local=local,
            end_to_end=tuned,
            training=report,
            seconds=seconds,
            generation=samples,
        )
        if save_weights:
            t.save(model.state_dict(), output / f"{seed}-{name}-weights.pt")
    (output / f"{seed}.json").write_text(
        json.dumps(
            dict(seed=seed, steps=steps, torch=t.__version__, results=result), indent=2
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("source", "corpus", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--save-weights", action="store_true")
    args = parser.parse_args()
    t.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / f"{args.seed}.json").exists():
        parser.error("seed already recorded")
    run(args.source, args.corpus, args.seed, args.output, args.steps, args.save_weights)
