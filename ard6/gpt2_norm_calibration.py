"""Calibrate only the existing final GPT-2 LayerNorm affine parameters."""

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


@t.no_grad()
def normalized_input(model, x):
    recorded = []
    norm = model.transformer.ln_f
    handle = norm.register_forward_pre_hook(lambda _, args: recorded.append(args[0]))
    try:
        model.transformer(x, use_cache=False)
    finally:
        handle.remove()
    return F.layer_norm(recorded[0], norm.normalized_shape, eps=norm.eps)


def logits(head, features, gamma, bias):
    return head(features * gamma + bias)


def validate(head, features, target, pair):
    with t.no_grad():
        out = logits(head, features, *pair)
        kl = (
            F.kl_div(out.log_softmax(-1), target.softmax(-1), reduction="batchmean")
            / features.shape[1]
        )
        agreement = (out.argmax(-1) == target.argmax(-1)).float().mean()
        return float(kl), float(agreement)


def calibrate_hidden(head, x, ref_hidden, vx, val_ref, gamma, bias):
    xbar, ybar = x.mean((0, 1)), ref_hidden.mean((0, 1))
    dx, dy = x - xbar, ref_hidden - ybar
    cov = (dx * dy).mean((0, 1))
    variance = dx.square().mean((0, 1))
    candidates = []
    best = None
    for penalty in (0.01, 0.1, 1.0):
        scale = (cov + penalty * gamma) / (variance + penalty)
        offset = ybar - scale * xbar
        for strength in (0.0, 0.25, 0.5, 1.0):
            pair = (gamma.lerp(scale, strength), bias.lerp(offset, strength))
            kl, agree = validate(head, vx, val_ref, pair)
            candidates.append(
                dict(penalty=penalty, strength=strength, kl=kl, agreement=agree)
            )
            key = (kl, strength)
            if best is None or key < best[0]:
                best = (key, pair, candidates[-1])
    return best[1], dict(selected=best[2], validation=candidates)


def calibrate_logits(head, x, ref, vx, val_ref, gamma, bias, seed):
    pair = [t.nn.Parameter(w.detach().clone()) for w in (gamma, bias)]
    opt = t.optim.AdamW(pair, lr=0.003, weight_decay=0)
    rng = t.Generator().manual_seed(seed)
    best = None
    history = []
    for step in range(33):
        if step % 4 == 0:
            kl, agree = validate(head, vx, val_ref, pair)
            history.append(dict(step=step, kl=kl, agreement=agree))
            if best is None or kl < best[0]:
                best = (kl, [w.detach().clone() for w in pair], history[-1])
        if step < 32:
            ids = t.randint(len(x), (4,), generator=rng)
            out = logits(head, x[ids], *pair)
            loss = F.cross_entropy(
                out.flatten(0, 1), ref[ids].softmax(-1).flatten(0, 1)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return best[1], dict(selected=best[2], validation=history)


def run(source, corpus, weights, output, seed):
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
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
        windows(corpus, tokenizer, name, seed + i * 10000, count)
        for i, (name, count) in enumerate(
            (("train", 32), ("validation", 8), ("test", 24))
        )
    ]
    with t.no_grad():
        ref_h = teacher.transformer(train[:, :-1], use_cache=False).last_hidden_state
        ref, val_ref, test_ref = (
            teacher(inp[:, :-1], use_cache=False).logits for inp in (train, val, test)
        )
        x, vx = (normalized_input(model, inp[:, :-1]) for inp in (train, val))
        norm = model.transformer.ln_f
        original = tuple(w.detach().clone() for w in (norm.weight, norm.bias))
        t.testing.assert_close(
            logits(model.lm_head, vx, *original),
            model(val[:, :-1], use_cache=False).logits,
            atol=1e-4,
            rtol=1e-5,
        )
    candidates = {"base": (original, {}, 0.0)}
    for name, fit, input_ref in (
        ("hidden", calibrate_hidden, ref_h),
        ("logits", calibrate_logits, ref),
    ):
        start = perf_counter()
        extra = (seed,) if name == "logits" else ()
        pair, record = fit(model.lm_head, x, input_ref, vx, val_ref, *original, *extra)
        candidates[name] = (pair, record, perf_counter() - start)
    prompts = [tokenizer(group[0], return_tensors="pt").input_ids for group in PROMPTS]
    expected = [decode(teacher, p, 6)[0] for p in prompts]
    results = {}
    for name, (pair, record, seconds) in candidates.items():
        with t.no_grad():
            norm.weight.copy_(pair[0])
            norm.bias.copy_(pair[1])
        generation = []
        for prompt, target in zip(prompts, expected):
            made, error, agree, cache_bytes, _ = decode(model, prompt, 6)
            prefix = next(
                (i for i, (a, b) in enumerate(zip(made, target)) if a != b), 6
            )
            generation.append(
                dict(
                    tokens=made,
                    teacher_tokens=target,
                    prefix=prefix,
                    cache_error=error,
                    cache_matches=agree,
                    cache_bytes=cache_bytes,
                )
            )
        results[name] = dict(
            metrics=score(model, test_ref, test),
            calibration=record,
            seconds=seconds,
            generation=generation,
        )
    with weights.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    (output / f"{seed}.json").write_text(
        json.dumps(dict(seed=seed, checkpoint=digest, results=results), indent=2)
        + chr(10)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("source", "corpus", "weights", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    t.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / f"{args.seed}.json").exists():
        parser.error("seed already recorded")
    run(args.source, args.corpus, args.weights, args.output, args.seed)
