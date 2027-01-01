"""Verify validation constraints and quantify recovered and displaced candidates."""

import argparse
import json
from itertools import combinations
from pathlib import Path
from statistics import mean

from .verify_gpt2_data import write_summary


def verify(root, earlier):
    earlier_tests = {
        h
        for path in earlier.glob("22*.json")
        for h in json.loads(path.read_text())["windows"]["test"]
    }
    rows = []
    digest = None
    seen_test = set()
    for seed in range(2301, 2306):
        record = json.loads((root / f"{seed}.json").read_text())
        assert record["seed"] == seed
        digest = digest or record["checkpoint"]
        assert record["checkpoint"] == digest
        parts = record["windows"]
        assert [len(parts[x]) for x in ("train", "validation", "test")] == [64, 12, 24]
        assert not any(set(a) & set(b) for a, b in combinations(parts.values(), 2))
        labels, actual = record["teacher"], record["actual"]
        n = 16 * len(parts["test"])
        assert len(labels) == len(actual) == n
        arms = record["results"]
        assert set(arms) == {"baseline", "middle", "final"}
        assert (
            arms["middle"]["fit"]["validation"][0]
            == arms["final"]["fit"]["validation"][0]
        )
        baseline = arms["baseline"]
        missing = [i for i, rank in enumerate(baseline["rank"]) if rank > 100]
        present = [i for i, rank in enumerate(baseline["rank"]) if rank <= 100]
        row = dict(
            seed=seed,
            baseline_missing=len(missing),
            prior_test_overlap=len(set(parts["test"]) & earlier_tests),
            within_study_test_overlap=len(set(parts["test"]) & seen_test),
        )
        seen_test.update(parts["test"])
        for name, arm in arms.items():
            if name != "baseline":
                fit = arm["fit"]
                trace = fit["validation"]
                assert [r["alpha"] for r in trace] == [0, 0.125, 0.25, 0.5, 1]
                feasible = [r for r in trace if r["top100"] >= trace[0]["top100"]]
                assert (
                    fit["alpha"]
                    == max(
                        feasible, key=lambda r: (r["agreement"], -r["kl"], -r["alpha"])
                    )["alpha"]
                )
                ridge = fit["ridge"]
                assert (
                    ridge["selected"]
                    == min(ridge["validation"], key=lambda r: r["mse"])["penalty"]
                )
                row[f"{name}_alpha"] = fit["alpha"]
                if fit["alpha"] == 0:
                    assert (
                        arm["ids"] == baseline["ids"]
                        and arm["rank"] == baseline["rank"]
                    )
            ids, ranks = arm["ids"], arm["rank"]
            assert len(ids) == len(ranks) == n
            assert all(
                rank >= 1 and (rank == 1 or student != teacher)
                for rank, student, teacher in zip(ranks, ids, labels, strict=True)
            )
            row[f"{name}_agreement"] = (
                sum(x == y for x, y in zip(ids, labels, strict=True)) / n
            )
            row[f"{name}_accuracy"] = (
                sum(x == y for x, y in zip(ids, actual, strict=True)) / n
            )
            for k in (5, 20, 100):
                row[f"{name}_top{k}"] = sum(rank <= k for rank in ranks) / n
            row[f"{name}_missing_recovered100"] = sum(
                ranks[i] <= 100 for i in missing
            ) / len(missing)
            row[f"{name}_missing_recovered1"] = sum(
                ids[i] == labels[i] for i in missing
            ) / len(missing)
            row[f"{name}_present_retained100"] = sum(
                ranks[i] <= 100 for i in present
            ) / len(present)
            for key in ("nll", "kl", "hidden_mse"):
                row[f"{name}_{key}"] = arm[key]
            for sample, ref in zip(
                arm["generation"], baseline["generation"], strict=True
            ):
                assert sample["teacher_tokens"] == ref["teacher_tokens"]
                assert sample["cache_bytes"] == ref["cache_bytes"]
                pairs = list(
                    zip(sample["tokens"], sample["teacher_tokens"], strict=True)
                )
                assert len(pairs) == 6
                assert sample["prefix"] == next(
                    (i for i, (a, b) in enumerate(pairs) if a != b), 6
                )
            row[f"{name}_prefix"] = mean(s["prefix"] for s in arm["generation"])
            row[f"{name}_cache_matches"] = sum(
                s["cache_matches"] for s in arm["generation"]
            )
        for k in ("agreement", "top100", "prefix"):
            row[f"middle_minus_baseline_{k}"] = (
                row[f"middle_{k}"] - row[f"baseline_{k}"]
            )
            row[f"final_minus_baseline_{k}"] = row[f"final_{k}"] - row[f"baseline_{k}"]
            row[f"middle_minus_final_{k}"] = row[f"middle_{k}"] - row[f"final_{k}"]
        rows.append(row)
    write_summary(root, "paired", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("earlier", type=Path)
    args = parser.parse_args()
    verify(args.root, args.earlier)
