"""Summarize paired held-out quality at six and eight shared calls."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .verify_gpt2_choice import verify_checkpoint


def verify(root, previous):
    rows = []
    for seed in range(1701, 1706):
        entries = [
            json.loads((d / f"{seed}.json").read_text()) for d in (previous, root)
        ]
        assert all(x["seed"] == seed for x in entries)
        assert entries[1]["calls"] == 8
        row = dict(seed=seed)
        for calls, record in zip((6, 8), entries):
            assert np.array(record["trained"]["token_top1"]).shape == (24, 16)
            scores = record["trained"]
            for metric in ("agreement", "kl", "nll", "weight_parameters"):
                row[f"depth{calls}_{metric}"] = scores[metric]
            samples = record["generation"]
            row[f"depth{calls}_prefix"] = np.mean([g["prefix"] for g in samples])
            row[f"depth{calls}_cache_agreement"] = sum(
                g["cache_agreement"] for g in samples
            )
            row[f"depth{calls}_cache_max_error"] = max(
                g["cache_error"] for g in samples
            )
        for metric in ("agreement", "kl", "nll", "prefix"):
            row[f"delta_{metric}"] = row[f"depth8_{metric}"] - row[f"depth6_{metric}"]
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
            half = 2.776445 * v.std(ddof=1) / np.sqrt(5)
            writer.writerow([key, m, np.median(v), min(v), max(v), m - half, m + half])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument(
        "--checkpoint-audit", nargs=3, type=Path, metavar=("MODEL", "CORPUS", "WEIGHTS")
    )
    args = parser.parse_args()
    verify(args.root, args.previous)
    if args.checkpoint_audit:
        verify_checkpoint(args.root, *args.checkpoint_audit)
