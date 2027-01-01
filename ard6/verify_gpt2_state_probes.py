"""Audit split manifests, validation choices and candidate recovery."""

import argparse
import json
import math
from itertools import combinations
from pathlib import Path

from .verify_gpt2_data import write_summary


def verify(root, earlier):
    prior_test = {
        h
        for path in earlier.glob("21*.json")
        for h in json.loads(path.read_text())["window_hashes"]
    }
    rows = []
    checkpoint = None
    for seed in range(2201, 2206):
        trial = json.loads((root / f"{seed}.json").read_text())
        assert trial["seed"] == seed
        checkpoint = checkpoint or trial["checkpoint"]
        assert trial["checkpoint"] == checkpoint
        parts = trial["windows"]
        assert [len(parts[x]) for x in ("train", "validation", "test")] == [64, 12, 24]
        assert not any(set(a) & set(b) for a, b in combinations(parts.values(), 2))
        labels, actual = (trial[x] for x in ("teacher", "actual"))
        count = 16 * len(parts["test"])
        assert len(labels) == len(actual) == count
        results = trial["results"]
        assert set(results) == {"baseline", "middle", "late", "final"}
        missing = [
            i for i, rank in enumerate(results["baseline"]["rank"]) if rank > 100
        ]
        present = [
            i for i, rank in enumerate(results["baseline"]["rank"]) if rank <= 100
        ]
        row = dict(
            seed=seed,
            baseline_missing=len(missing),
            previous_test_window_overlap=len(prior_test & set(parts["test"])),
        )
        for stage, result in results.items():
            ids, ranks = result["ids"], result["rank"]
            assert len(ids) == len(ranks) == count
            assert all(
                1 <= rank <= 50257 and (rank == 1 or i != y)
                for rank, i, y in zip(ranks, ids, labels, strict=True)
            )
            if stage != "baseline":
                fit = result["fit"]
                trace = fit["validation"]
                assert [x["penalty"] for x in trace] == [0.01, 0.1, 1.0, 10.0]
                assert min(trace, key=lambda x: x["mse"])["penalty"] == fit["selected"]
            for key in ("nll", "kl", "hidden_mse"):
                assert math.isfinite(result[key]) and result[key] >= 0
                row[f"{stage}_{key}"] = result[key]
            row[f"{stage}_agreement"] = (
                sum(x == y for x, y in zip(ids, labels, strict=True)) / count
            )
            row[f"{stage}_accuracy"] = (
                sum(x == y for x, y in zip(ids, actual, strict=True)) / count
            )
            for k in (5, 20, 100):
                row[f"{stage}_top{k}"] = sum(rank <= k for rank in ranks) / count
            row[f"{stage}_missing_recovered100"] = sum(
                ranks[i] <= 100 for i in missing
            ) / len(missing)
            row[f"{stage}_missing_recovered1"] = sum(
                ids[i] == labels[i] for i in missing
            ) / len(missing)
            row[f"{stage}_present_retained100"] = sum(
                ranks[i] <= 100 for i in present
            ) / len(present)
        for stage in ("middle", "late", "final"):
            row[f"{stage}_minus_baseline_top100"] = (
                row[f"{stage}_top100"] - row["baseline_top100"]
            )
        for stage in ("middle", "late"):
            for key in ("agreement", "top100", "missing_recovered100"):
                row[f"{stage}_minus_final_{key}"] = (
                    row[f"{stage}_{key}"] - row[f"final_{key}"]
                )
        rows.append(row)
    write_summary(root, "paired", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("earlier", type=Path)
    args = parser.parse_args()
    verify(args.root, args.earlier)
