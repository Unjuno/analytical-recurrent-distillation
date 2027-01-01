"""Audit token-local routing decisions and summarize the paired test results."""

import argparse
import json
from itertools import combinations
from pathlib import Path
from statistics import mean

from .verify_gpt2_data import write_summary
from .verify_gpt2_generation_gate import check_prefixes


def verify(root, prior, hidden=False):
    old_test = {
        h
        for path in prior.glob("2[45]*.json")
        for h in json.loads(path.read_text())["windows"]["test"]
    }
    rows = []
    digest = None
    seen = set()
    first_seed = 2601 if hidden else 2501
    for seed in range(first_seed, first_seed + 5):
        rec = json.loads((root / f"{seed}.json").read_text())
        assert rec["seed"] == seed
        digest = digest or rec["checkpoint"]
        assert rec["checkpoint"] == digest
        parts = rec["windows"]
        assert [len(parts[k]) for k in ("train", "validation", "test")] == [64, 12, 24]
        assert not any(set(a) & set(b) for a, b in combinations(parts.values(), 2))
        tests = set(parts["test"])
        row = dict(
            seed=seed,
            prior_test_overlap=len(tests & old_test),
            within_study_test_overlap=len(tests & seen),
        )
        seen.update(tests)
        trace = rec["validation"]
        thresholds = [x["threshold"] for x in trace]
        if hidden:
            assert thresholds[0] == "off" and thresholds[-1] == "on"
            assert len(thresholds) == 7 and thresholds[1:-1] == sorted(
                thresholds[1:-1], reverse=True
            )
            router = rec["router_fit"]
            assert (
                router["selected"]
                == min(router["validation"], key=lambda r: r["mse"])["penalty"]
            )
            counts = rec["train_label_counts"]
            assert set(counts) == {"-1", "0", "1"} and sum(counts.values()) == 512
        else:
            assert thresholds == [0, 0.25, 0.5, 1, 2, 4, None]
        assert trace[0]["routed"] == 0 and trace[-1]["routed"] == 192
        assert [x["routed"] for x in trace] == sorted(x["routed"] for x in trace)
        best = max(
            (r for r in trace if r["top100"] >= trace[0]["top100"]),
            key=lambda r: (r["agreement"], -r["kl"], -r["routed"]),
        )
        assert rec["threshold"] == best["threshold"]
        ridge = rec["ridge"]
        assert (
            ridge["selected"]
            == min(ridge["validation"], key=lambda r: r["mse"])["penalty"]
        )
        baseline = rec["results"]["baseline"]
        labels, actual = rec["teacher"], rec["actual"]
        assert len(labels) == len(actual) == 384
        for name, arm in rec["results"].items():
            assert len(arm["ids"]) == len(arm["rank"]) == len(arm["mask"]) == 384
            assert all(
                mask or a == b
                for mask, a, b in zip(
                    arm["mask"], arm["ids"], baseline["ids"], strict=True
                )
            )
            row[f"{name}_routed"] = mean(arm["mask"])
            row[f"{name}_agreement"] = mean(
                a == b for a, b in zip(arm["ids"], labels, strict=True)
            )
            row[f"{name}_accuracy"] = mean(
                a == b for a, b in zip(arm["ids"], actual, strict=True)
            )
            row[f"{name}_top100"] = mean(r <= 100 for r in arm["rank"])
            for k in ("kl", "nll"):
                row[f"{name}_{k}"] = arm[k]
            for group, samples in arm["generation"].items():
                values = []
                queries, routed, matches = 0, 0, 0
                for case, expected, frozen in zip(
                    samples,
                    rec["expected"][group],
                    baseline["generation"][group],
                    strict=True,
                ):
                    check_prefixes(case["tokens"], expected, case["prefixes"])
                    assert case["cache_bytes"] == frozen["cache_bytes"]
                    assert case["route_queries"] == 6 * len(expected)
                    assert 0 <= case["routed"] <= case["route_queries"]
                    queries += case["route_queries"]
                    routed += case["routed"]
                    matches += case["cache_matches"]
                    values.extend(case["prefixes"])
                assert len(values) == (24 if group == "wiki" else 5)
                row[f"{name}_{group}_prefix"] = mean(values)
                row[f"{name}_{group}_first"] = mean(v > 0 for v in values)
                row[f"{name}_{group}_routed"] = routed / queries
                row[f"{name}_{group}_cache_matches"] = matches
        fixed = rec["results"]["fixed"]["ids"]
        routed = rec["results"]["routed"]
        assert all(
            not m or x == y
            for m, x, y in zip(routed["mask"], routed["ids"], fixed, strict=True)
        )
        for selected, name in ((True, "selected"), (False, "protected")):
            cases = [
                (b, f, y)
                for m, b, f, y in zip(
                    routed["mask"], baseline["ids"], fixed, labels, strict=True
                )
                if m == selected
            ]
            row[f"{name}_fixed_rescues"] = sum(b != y and f == y for b, f, y in cases)
            row[f"{name}_fixed_breaks"] = sum(b == y and f != y for b, f, y in cases)
        for key in ("agreement", "top100", "wiki_prefix", "hand_prefix"):
            for control in ("baseline", "fixed"):
                row[f"routed_minus_{control}_{key}"] = (
                    row[f"routed_{key}"] - row[f"{control}_{key}"]
                )
        rows.append(row)
    write_summary(root, "paired", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("--hidden", action="store_true")
    args = parser.parse_args()
    verify(args.root, args.prior, args.hidden)
