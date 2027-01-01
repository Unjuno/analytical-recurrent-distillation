"""Summarize paired frozen-anchor and fully averaged eight-call students."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .verify_gpt2_choice import verify_checkpoint


def summarize(root, previous):
    rows = []
    for seed in range(1701, 1706):
        control = json.loads((previous / f"{seed}.json").read_text())
        anchor = json.loads((root / f"{seed}.json").read_text())
        assert anchor["seed"] == control["seed"] == seed
        assert anchor["calls"] == control["calls"] == 8
        assert anchor["anchored"] and not control.get("anchored", False)
        row = dict(seed=seed)
        for label, trial in (("control", control), ("anchor", anchor)):
            for metric in ("agreement", "nll", "kl", "weight_parameters"):
                row[f"{label}_{metric}"] = trial["trained"][metric]
            gen = trial["generation"]
            assert len(gen) == 5
            for a, b in zip(gen, control["generation"]):
                assert a["teacher_tokens"] == b["teacher_tokens"]
            row[f"{label}_prefix"] = np.mean([g["prefix"] for g in gen])
            row[f"{label}_cache_agreement"] = sum(g["cache_agreement"] for g in gen)
            row[f"{label}_cache_max_error"] = max(g["cache_error"] for g in gen)
        for metric in ("agreement", "nll", "kl", "prefix"):
            row[f"delta_{metric}"] = row[f"anchor_{metric}"] - row[f"control_{metric}"]
        rows.append(row)
    with (root / "metrics.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (root / "summary.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["metric", "mean", "median", "min", "max", "lo95", "hi95"])
        for key in list(rows[0])[1:]:
            v = np.array([r[key] for r in rows])
            m = v.mean()
            half = 2.776445 * v.std(ddof=1) / np.sqrt(len(v))
            writer.writerow([key, m, np.median(v), min(v), max(v), m - half, m + half])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument(
        "--checkpoint-audit", nargs=3, type=Path, metavar=("MODEL", "CORPUS", "WEIGHTS")
    )
    args = parser.parse_args()
    summarize(args.root, args.previous)
    if args.checkpoint_audit:
        verify_checkpoint(args.root, *args.checkpoint_audit)
