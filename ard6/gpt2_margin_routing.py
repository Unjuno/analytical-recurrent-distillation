"""Select token-local residual readout corrections by the student's own margin."""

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


THRESHOLDS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, None)


def gate(base, threshold):
    if threshold is None:
        return t.ones(base.shape[:-1], dtype=t.bool, device=base.device)
    if threshold == 0:
        return t.zeros(base.shape[:-1], dtype=t.bool, device=base.device)
    leaders = base.topk(2).values
    return leaders[..., 0] - leaders[..., 1] < threshold


def select(base, delta, reference):
    expected = reference.argmax(-1, keepdim=True)
    probability = reference.softmax(-1)
    trace = []
    for threshold in THRESHOLDS:
        mask = gate(base, threshold)
        scores = t.where(mask[..., None], base + delta, base)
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
        (row for row in trace if row["top100"] >= trace[0]["top100"]),
        key=lambda r: (r["agreement"], -r["kl"], -r["routed"]),
    )
    return best["threshold"], trace


@contextmanager
def apply(model, weight, bias, threshold):
    calls = []

    def hook(module, inputs, base):
        mask = gate(base, threshold)
        calls.append(dict(total=mask.numel(), routed=int(mask.sum())))
        if threshold == 0:
            return base
        if threshold is None:
            return base + F.linear(inputs[0] @ weight + bias, module.weight)
        result = base.clone()
        result[mask] += F.linear(inputs[0][mask] @ weight + bias, module.weight)
        return result

    handle = model.lm_head.register_forward_hook(hook)
    try:
        yield calls
    finally:
        handle.remove()


def eval_prompts(model, batches, reference, calls):
    rows = []
    for batch, expected in zip(batches, reference, strict=True):
        start = len(calls)
        case = generate(model, batch, audit=True)
        case["prefixes"] = prefixes(case["tokens"], expected)
        # Cached queries and full recomputations alternate in generate(audit=True).
        cache_path = calls[start::2]
        case["routed"] = sum(x["routed"] for x in cache_path)
        case["route_queries"] = sum(x["total"] for x in cache_path)
        rows.append(case)
    return rows


@t.inference_mode()
def run(source, corpus, weights, output, seed):
    tok, teacher, model, data, hashes, states, targets = collect(
        source, corpus, weights, seed
    )
    train, val, test = (state["final"] for state in states)
    weight, bias, ridge = probe(train, targets[0] - train, val, targets[1] - val)
    threshold, trace = select(
        model.lm_head(val),
        model.lm_head(val @ weight + bias),
        model.lm_head(targets[1]),
    )
    actual = data[2][:, 1:].flatten()
    reference = model.lm_head(targets[2])
    base, correction = model.lm_head(test), model.lm_head(test @ weight + bias)
    groups = dict(
        wiki=[data[2][:, :8]],
        hand=[tok(group[0], return_tensors="pt").input_ids for group in PROMPTS],
    )
    expected = {
        name: [generate(teacher, p)["tokens"] for p in batch]
        for name, batch in groups.items()
    }
    results = {}
    for arm, limit in (("baseline", 0.0), ("fixed", None), ("routed", threshold)):
        mask = gate(base, limit)
        logits = t.where(mask[..., None], base + correction, base)
        hidden = test + mask[..., None] * (test @ weight + bias)
        row = compare(logits, reference, actual, hidden, targets[2])
        row["mask"] = mask.tolist()
        assert t.equal(logits[~mask], base[~mask])
        with apply(model, weight, bias, limit) as calls:
            sample = model(data[2][:2, :-1], use_cache=False).logits.flatten(0, 1)
            t.testing.assert_close(sample, logits[:32], atol=4e-4, rtol=5e-5)
            row["generation"] = {
                name: eval_prompts(model, batch, expected[name], calls)
                for name, batch in groups.items()
            }
        results[arm] = row
    with weights.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    evidence = dict(
        seed=seed,
        checkpoint=digest,
        windows=hashes,
        ridge=ridge,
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
