"""Predict residual correction benefit before the tied vocabulary projection."""

import argparse
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

import torch as t
from torch.nn import functional as F

from .gpt2_generation_gate import generate, prefixes
from .gpt2_pilot import PROMPTS
from .gpt2_state_probes import collect, compare, probe


def gains(head, hidden, correction, target):
    """Signed change in teacher Top-1, with labels used only during fitting."""
    winner = head(target).argmax(-1)
    fixed = head(hidden + correction).argmax(-1) == winner
    base = head(hidden).argmax(-1) == winner
    return (fixed.float() - base.float()).unsqueeze(-1)


def route(hidden, vector, intercept, threshold):
    if threshold == "off":
        return t.zeros(hidden.shape[:-1], dtype=t.bool, device=hidden.device)
    if threshold == "on":
        return t.ones(hidden.shape[:-1], dtype=t.bool, device=hidden.device)
    return (hidden @ vector + intercept).squeeze(-1) > threshold


def select(hidden, base, fixed, reference, vector, intercept, cutoffs):
    expected = reference.argmax(-1, keepdim=True)
    probability = reference.softmax(-1)
    trace = []
    for threshold in cutoffs:
        mask = route(hidden, vector, intercept, threshold)
        scores = t.where(mask[..., None], fixed, base)
        rank = 1 + (scores > scores.gather(-1, expected)).sum(-1)
        trace.append(
            dict(
                threshold=threshold,
                routed=int(mask.sum()),
                agreement=int((scores.argmax(-1, keepdim=True) == expected).sum()),
                top100=int((rank <= 100).sum()),
                kl=float(
                    F.kl_div(scores.log_softmax(-1), probability, reduction="batchmean")
                ),
            )
        )
    best = max(
        (r for r in trace if r["top100"] >= trace[0]["top100"]),
        key=lambda r: (r["agreement"], -r["kl"], -r["routed"]),
    )
    return best["threshold"], trace


@contextmanager
def attach(model, weight, bias, vector, intercept, threshold):
    calls = []

    def hook(_module, inputs):
        source = inputs[0]
        mask = route(source, vector, intercept, threshold)
        calls.append((mask.numel(), int(mask.sum())))
        if threshold == "off":
            return inputs
        if threshold == "on":
            return (source + source @ weight + bias,)
        corrected = source.clone()
        corrected[mask] += source[mask] @ weight + bias
        return (corrected,)

    handle = model.lm_head.register_forward_pre_hook(hook)
    try:
        yield calls
    finally:
        handle.remove()


@t.inference_mode()
def run(source, corpus, weights, output, seed):
    tok, teacher, model, data, hashes, states, targets = collect(
        source, corpus, weights, seed
    )
    train, val, test = (state["final"] for state in states)
    residual_train, router_train = train.split(len(train) // 2)
    residual_target, router_target = targets[0].split(len(train) // 2)
    weight, bias, ridge = probe(
        residual_train, residual_target - residual_train, val, targets[1] - val
    )
    head = model.lm_head
    train_labels = gains(
        head, router_train, router_train @ weight + bias, router_target
    )
    val_labels = gains(head, val, val @ weight + bias, targets[1])
    vector, intercept, router_fit = probe(router_train, train_labels, val, val_labels)
    scores = (router_train @ vector + intercept).flatten()
    cutoffs = [
        "off",
        *t.quantile(scores, t.tensor([0.9, 0.75, 0.5, 0.25, 0.1])).tolist(),
        "on",
    ]
    threshold, trace = select(
        val,
        head(val),
        head(val + val @ weight + bias),
        head(targets[1]),
        vector,
        intercept,
        cutoffs,
    )
    actual = data[2][:, 1:].flatten()
    reference = head(targets[2])
    groups = dict(
        wiki=[data[2][:, :8]],
        hand=[tok(group[0], return_tensors="pt").input_ids for group in PROMPTS],
    )
    expected = {
        name: [generate(teacher, p)["tokens"] for p in batch]
        for name, batch in groups.items()
    }
    results = {}
    for arm, limit in (("baseline", "off"), ("fixed", "on"), ("routed", threshold)):
        mask = route(test, vector, intercept, limit)
        hidden = test + mask[:, None] * (test @ weight + bias)
        logits = head(hidden)
        row = compare(logits, reference, actual, hidden, targets[2])
        row["mask"] = mask.tolist()
        with attach(model, weight, bias, vector, intercept, limit) as calls:
            sample = model(data[2][:2, :-1], use_cache=False).logits.flatten(0, 1)
            t.testing.assert_close(sample, logits[:32], atol=4e-4, rtol=5e-5)
            groups_out = {}
            for name, batches in groups.items():
                cases = []
                for batch, teacher_tokens in zip(batches, expected[name], strict=True):
                    start = len(calls)
                    case = generate(model, batch, audit=True)
                    path = calls[start::2]
                    case["route_queries"] = sum(n for n, _ in path)
                    case["routed"] = sum(n for _, n in path)
                    case["prefixes"] = prefixes(case["tokens"], teacher_tokens)
                    cases.append(case)
                groups_out[name] = cases
        row["generation"] = groups_out
        results[arm] = row
    with weights.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    evidence = dict(
        seed=seed,
        checkpoint=digest,
        windows=hashes,
        ridge=ridge,
        router_fit=router_fit,
        train_label_counts={str(k): int((train_labels == k).sum()) for k in (-1, 0, 1)},
        threshold=threshold,
        validation=trace,
        teacher=reference.argmax(-1).tolist(),
        expected=expected,
        actual=actual.tolist(),
        results=results,
    )
    (output / f"{seed}.json").write_text(
        json.dumps(evidence, separators=(",", ":")) + chr(10)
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
