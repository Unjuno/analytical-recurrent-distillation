"""Compare six-call frozen anchors to existing matched seed controls."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .verify_gpt2_choice import verify_checkpoint


def compare(root, averaged, anchor8):
    rows = []
    for seed in range(1701, 1706):
        trials = {
            name: json.loads((path / f"{seed}.json").read_text())
            for name, path in (
                ("averaged6", averaged),
                ("anchor6", root),
                ("anchor8", anchor8),
            )
        }
        for name, trial in trials.items():
            assert trial["seed"] == seed
            assert trial.get("calls", 6) == int(name[-1])
            assert trial.get("anchored", False) == name.startswith("anchor")
            assert len(trial["generation"]) == 5
        row = {"seed": seed}
        for name, trial in trials.items():
            for metric in ("agreement", "nll", "kl", "weight_parameters"):
                row[f"{name}_{metric}"] = trial["trained"][metric]
            generation = trial["generation"]
            for g, ref in zip(generation, trials["averaged6"]["generation"]):
                assert g["teacher_tokens"] == ref["teacher_tokens"]
                assert g["prefix"] == next(
                    (
                        i
                        for i, (x, y) in enumerate(
                            zip(g["tokens"], g["teacher_tokens"])
                        )
                        if x != y
                    ),
                    8,
                )
            row[f"{name}_prefix"] = np.mean([g["prefix"] for g in generation])
            row[f"{name}_cache_matches"] = sum(g["cache_agreement"] for g in generation)
            row[f"{name}_cache_error"] = max(g["cache_error"] for g in generation)
        for name in ("averaged6", "anchor8"):
            for metric in ("agreement", "nll", "kl", "prefix"):
                row[f"anchor6_minus_{name}_{metric}"] = (
                    row[f"anchor6_{metric}"] - row[f"{name}_{metric}"]
                )
        rows.append(row)
    with (root / "metrics.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (root / "summary.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["metric", "mean", "median", "min", "max", "lo95", "hi95"])
        for field in list(rows[0])[1:]:
            v = np.array([r[field] for r in rows])
            m = v.mean()
            half = 2.776445 * v.std(ddof=1) / np.sqrt(len(v))
            writer.writerow(
                [field, m, np.median(v), min(v), max(v), m - half, m + half]
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "averaged", "anchor8"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--checkpoint-audit", nargs=3, type=Path, metavar=("MODEL", "CORPUS", "WEIGHTS")
    )
    args = parser.parse_args()
    compare(args.root, args.averaged, args.anchor8)
    if args.checkpoint_audit:
        verify_checkpoint(args.root, *args.checkpoint_audit)
