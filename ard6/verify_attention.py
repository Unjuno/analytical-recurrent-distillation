"""Verify saved attention pilot outputs, cache correctness and storage."""

import argparse
import csv
import json
from pathlib import Path

import torch as t

from .transformer_attention import Model, check_cache, dataset


@t.inference_mode()
def audit(root):
    rows = []
    for seed in range(1601, 1606):
        x, y = dataset(seed)[-1]
        stats = json.loads((root / f"{seed}.json").read_text())
        raw = t.load(root / f"{seed}-logits.pt", weights_only=True)
        states = t.load(root / f"{seed}-models.pt", weights_only=True)
        t.testing.assert_close(raw["y"], y)
        teacher = raw["teacher"]
        for name, unique, calls in (
            ("teacher", 4, 4),
            ("untied", 2, 2),
            ("shared", 1, 2),
        ):
            model = Model(unique, calls).eval()
            model.load_state_dict(states[name])
            logits = model(x)
            t.testing.assert_close(logits, raw[name], atol=1e-5, rtol=1e-5)
            agreement = (logits.argmax(1) == teacher.argmax(1)).float().mean().item()
            accuracy = (logits.argmax(1) == y).float().mean().item()
            assert abs(agreement - stats[name]["agreement"]) < 1e-7
            assert abs(accuracy - stats[name]["accuracy"]) < 1e-7
            cache = check_cache(model, x)
            assert cache["cache_bytes"] == stats[name]["cache_bytes"]
            rows.append(
                dict(
                    seed=seed,
                    model=name,
                    agreement=agreement,
                    accuracy=accuracy,
                    parameters=stats[name]["parameters"],
                    **cache,
                )
            )
    with (root / "metrics.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    t.set_num_threads(1)
    audit(args.root)
