"""Compare corpus-only and greedy-prefix-constrained residual gain selection."""

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import torch as t

from .gpt2_pilot import cache_size
from .gpt2_residual_readout import attach, choose
from .gpt2_state_probes import collect, compare, probe


def generate(model, prompt, audit=False):
    current = prompt
    result = model(current, use_cache=True, logits_to_keep=1)
    tokens = []
    matches = 0
    max_error = 0.0
    for step in range(6):
        cached = result.logits[:, -1]
        next_token = cached.argmax(-1, keepdim=True)
        if audit:
            full = model(current, use_cache=False, logits_to_keep=1).logits[:, -1]
            matches += int((next_token[:, 0] == full.argmax(-1)).sum())
            max_error = max(max_error, float((cached - full).abs().max()))
        tokens.append(next_token)
        if step != 5:
            current = t.cat((current, next_token), dim=1)
            result = model(
                next_token,
                past_key_values=result.past_key_values,
                use_cache=True,
                logits_to_keep=1,
            )
    return dict(
        tokens=t.cat(tokens, dim=1).tolist(),
        cache_matches=matches,
        cache_error=max_error,
        cache_bytes=cache_size(result.past_key_values),
    )


def prefixes(tokens, reference):
    return [
        next((i for i, (a, b) in enumerate(zip(row, target, strict=True)) if a != b), 6)
        for row, target in zip(tokens, reference, strict=True)
    ]


def select(trace, use_generation):
    base = trace[0]
    return max(
        (
            row
            for row in trace
            if row["top100"] >= base["top100"]
            and (not use_generation or sum(row["prefixes"]) >= sum(base["prefixes"]))
        ),
        key=lambda r: (r["agreement"], -r["kl"], -r["alpha"]),
    )["alpha"]


@t.inference_mode()
def run(source, corpus, weights, output, seed):
    _, teacher, model, data, hashes, states, targets = collect(
        source, corpus, weights, seed
    )
    prompt_hashes = {
        name: [hashlib.sha256(row[:8].numpy().tobytes()).hexdigest() for row in tokens]
        for name, tokens in zip(("train", "validation", "test"), data, strict=True)
    }
    assert all(not set(a) & set(b) for a, b in combinations(prompt_hashes.values(), 2))
    val_prompt, test_prompt = (tokens[:, :8] for tokens in data[1:])
    val_teacher = generate(teacher, val_prompt)["tokens"]
    train, val, test = (state["final"] for state in states)
    weight, bias, ridge = probe(train, targets[0] - train, val, targets[1] - val)
    corpus_alpha, trace = choose(
        model.lm_head(val),
        model.lm_head(val @ weight + bias),
        model.lm_head(targets[1]),
    )
    for row in trace:
        with attach(model, "final", weight, bias, row["alpha"]):
            row["tokens"] = generate(model, val_prompt)["tokens"]
        row["prefixes"] = prefixes(row["tokens"], val_teacher)
    assert corpus_alpha == select(trace, False)
    gated = select(trace, True)
    alphas = dict(baseline=0.0, corpus=corpus_alpha, gated=gated)
    test_teacher = generate(teacher, test_prompt)["tokens"]
    actual = data[2][:, 1:].flatten()
    reference = model.lm_head(targets[2])
    results = {}
    for alpha in sorted(set(alphas.values())):
        hidden = test + alpha * (test @ weight + bias)
        row = compare(model.lm_head(hidden), reference, actual, hidden, targets[2])
        with attach(model, "final", weight, bias, alpha):
            row["generation"] = generate(model, test_prompt, audit=True)
        row["generation"]["prefixes"] = prefixes(
            row["generation"]["tokens"], test_teacher
        )
        results[str(alpha)] = row
    with weights.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    record = dict(
        seed=seed,
        checkpoint=digest,
        windows=hashes,
        prompt_hashes=prompt_hashes,
        fit=ridge,
        validation=trace,
        validation_teacher=val_teacher,
        alphas=alphas,
        results=results,
        test_teacher=test_teacher,
        teacher_ids=reference.argmax(-1).tolist(),
        actual=actual.tolist(),
    )
    (output / f"{seed}.json").write_text(
        json.dumps(record, separators=(",", ":")) + chr(10)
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
