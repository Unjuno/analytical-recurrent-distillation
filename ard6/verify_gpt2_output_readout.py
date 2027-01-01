"""Audit matched supervision runs and paired readout metrics."""

import argparse
import json
from itertools import combinations
from pathlib import Path
from statistics import mean

from .verify_gpt2_data import write_summary
from .verify_gpt2_generation_gate import check_prefixes


def verify(root, prior):
    prior_test = {
        h
        for path in prior.glob("26*.json")
        for h in json.loads(path.read_text())["windows"]["test"]
    }
    rows = []
    digest = None
    seen = set()
    for seed in range(2701, 2706):
        rec = json.loads((root / f"{seed}.json").read_text())
        assert rec["seed"] == seed
        digest = digest or rec["checkpoint"]
        assert rec["checkpoint"] == digest
        parts = rec["windows"]
        assert [len(parts[name]) for name in ("train", "validation", "test")] == [
            64,
            12,
            24,
        ]
        assert not any(set(a) & set(b) for a, b in combinations(parts.values(), 2))
        hashes = set(parts["test"])
        row = dict(
            seed=seed,
            prior_test_overlap=len(hashes & prior_test),
            within_study_test_overlap=len(hashes & seen),
        )
        seen.update(hashes)
        ridge = rec["ridge"]
        assert (
            ridge["selected"]
            == min(ridge["validation"], key=lambda r: r["mse"])["penalty"]
        )
        arms = rec["results"]
        assert set(arms) == {"ridge", "hidden", "output"}
        assert (
            arms["hidden"]["fit"]["validation"][0]
            == arms["output"]["fit"]["validation"][0]
        )
        labels, actual = rec["teacher"], rec["actual"]
        assert len(labels) == len(actual) == 384
        for name, arm in arms.items():
            assert len(arm["ids"]) == len(arm["rank"]) == 384
            if name != "ridge":
                trace = arm["fit"]["validation"]
                assert [x["step"] for x in trace] == [0, 3, 6, 9, 12]
                assert (
                    arm["fit"]["selected"]
                    == max(trace, key=lambda r: (r["agreement"], -r["kl"], -r["step"]))[
                        "step"
                    ]
                )
                row[f"{name}_selected"] = arm["fit"]["selected"]
                if arm["fit"]["selected"] == 0:
                    assert arm["ids"] == arms["ridge"]["ids"]
            row[f"{name}_agreement"] = mean(
                a == b for a, b in zip(arm["ids"], labels, strict=True)
            )
            row[f"{name}_accuracy"] = mean(
                a == b for a, b in zip(arm["ids"], actual, strict=True)
            )
            for k in (5, 20, 100):
                row[f"{name}_top{k}"] = mean(r <= k for r in arm["rank"])
            for k in ("kl", "nll", "hidden_mse", "fit_seconds"):
                row[f"{name}_{k}"] = arm[k]
            for group, samples in arm["generation"].items():
                values = []
                matches = 0
                for case, expected, frozen in zip(
                    samples,
                    rec["expected"][group],
                    arms["ridge"]["generation"][group],
                    strict=True,
                ):
                    check_prefixes(case["tokens"], expected, case["prefixes"])
                    assert case["cache_bytes"] == frozen["cache_bytes"]
                    matches += case["cache_matches"]
                    values.extend(case["prefixes"])
                assert len(values) == (24 if group == "wiki" else 5)
                row[f"{name}_{group}_prefix"] = mean(values)
                row[f"{name}_{group}_first"] = mean(p > 0 for p in values)
                row[f"{name}_{group}_cache_matches"] = matches
        for metric in (
            "agreement",
            "top100",
            "kl",
            "nll",
            "wiki_prefix",
            "hand_prefix",
        ):
            for control in ("ridge", "hidden"):
                row[f"output_minus_{control}_{metric}"] = (
                    row[f"output_{metric}"] - row[f"{control}_{metric}"]
                )
        rows.append(row)
    write_summary(root, "paired", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("prior", type=Path)
    args = parser.parse_args()
    verify(args.root, args.prior)
