"""Allocate one matched residual budget across the readout and two shared pairs."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch as t
from torch.nn import functional as F

from .gpt2_distill import attach_adapters, fold_adapters
from .gpt2_residual_readout import attach
from .gpt2_state_probes import compare
from .gpt2_update_placement import fit, generate_cases, prepare


def run(source, corpus, weights, prior, output, seed):
    raw = (prior / f"{seed}.json").read_bytes()
    previous = json.loads(raw)
    with weights.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    assert previous["seed"] == seed and previous["checkpoint"] == digest
    model, data, hashes, groups, expected, teacher_states, refs = prepare(
        source, corpus, weights, seed
    )
    assert previous["windows"] == hashes and previous["expected"] == expected
    actual = data["test"][:, 1:].flatten()
    target = refs["test"].flatten(0, 1)
    assert previous["teacher"] == target.argmax(-1).tolist()
    assert previous["actual"] == actual.tolist()
    with t.no_grad():
        base_val = model(data["validation"][:, :-1], use_cache=False).logits

    t.manual_seed(seed + 5000)
    blocks = model.transformer.h
    attached = attach_adapters(blocks[1:3], True, rank=8) + attach_adapters(
        blocks[3:5], True, rank=8
    )
    # Keep the middle factor initialization independent of the readout draw.
    t.manual_seed(seed + 5000)
    d = model.config.n_embd
    left = t.nn.Parameter(t.empty(d, 128).normal_(std=0.02 * (16 / 128) ** 0.5))
    right = t.nn.Parameter(t.zeros(128, d))
    params = [p for p in model.parameters() if p.requires_grad] + [left, right]
    assert sum(p.numel() for p in params) == 393216

    def predict(part, idx):
        hidden = model.transformer(
            data[part][idx, :-1], use_cache=False
        ).last_hidden_state
        return model.lm_head(hidden + (hidden @ left) @ right)

    with t.no_grad():
        t.testing.assert_close(
            predict("validation", slice(None)), base_val, atol=0, rtol=0
        )
    start = perf_counter()
    report = fit(predict, params, refs["train"], refs["validation"], seed)
    report["seconds"] = perf_counter() - start
    assert (
        report["validation"][0]
        == previous["results"]["readout"]["fit"]["validation"][0]
    )
    with t.inference_mode():
        before = predict("validation", slice(0, 2))
        fold_adapters(attached)
        matrix = left @ right
        for i in (1, 3):
            assert {id(p) for p in blocks[i].parameters()} == {
                id(p) for p in blocks[i + 1].parameters()
            }
        h = model.transformer(
            data["test"][:, :-1], use_cache=False
        ).last_hidden_state.flatten(0, 1)
        h = h + h @ matrix
        result = compare(
            model.lm_head(h), target, actual, h, teacher_states["test"].flatten(0, 1)
        )
        with attach(model, "final", matrix, t.zeros(d), 1.0):
            after = model(data["validation"][:2, :-1], use_cache=False).logits
            t.testing.assert_close(after, before, atol=4e-4, rtol=5e-5)
            observed = model(data["test"][:2, :-1], use_cache=False).logits.flatten(
                0, 1
            )
            t.testing.assert_close(
                observed, F.linear(h[:32], model.lm_head.weight), atol=4e-4, rtol=5e-5
            )
            result.update(
                fit=report, generation=generate_cases(model, groups, expected)
            )
    record = dict(
        seed=seed,
        checkpoint=digest,
        control_sha256=hashlib.sha256(raw).hexdigest(),
        windows=hashes,
        teacher=previous["teacher"],
        actual=previous["actual"],
        expected=expected,
        results={"split": result},
    )
    (output / f"{seed}.json").write_text(
        json.dumps(record, separators=(",", ":")) + chr(10)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("source", "corpus", "weights", "prior", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    t.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / f"{args.seed}.json").exists():
        parser.error("seed already recorded")
    run(args.source, args.corpus, args.weights, args.prior, args.output, args.seed)
