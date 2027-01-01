"""Verify gain selection and summarize held-out generation tradeoffs."""

import argparse
import json
from itertools import combinations
from pathlib import Path
from statistics import mean

from .verify_gpt2_data import write_summary


def check_prefixes(tokens, expected, reported):
    pairs = list(zip(tokens, expected, reported, strict=True))
    for got, ref, p in pairs:
        compared = list(zip(got, ref, strict=True))
        assert len(compared) == 6
        assert p == next((i for i, (a, b) in enumerate(compared) if a != b), 6)


def verify(root, prior):
    earlier = {
        w
        for p in prior.glob("23*.json")
        for w in json.loads(p.read_text())["windows"]["test"]
    }
    seen, rows, digest = set(), [], None
    for seed in range(2401, 2406):
        record = json.loads((root / f"{seed}.json").read_text())
        assert record["seed"] == seed
        digest = digest or record["checkpoint"]
        assert record["checkpoint"] == digest
        parts = record["prompt_hashes"]
        assert [len(parts[key]) for key in ("train", "validation", "test")] == [
            64,
            12,
            24,
        ]
        for hashes in (parts, record["windows"]):
            assert not any(set(a) & set(b) for a, b in combinations(hashes.values(), 2))
        row = dict(
            seed=seed,
            prior_test_window_overlap=len(earlier & set(record["windows"]["test"])),
            earlier_test_prompt_overlap=len(seen & set(parts["test"])),
        )
        seen.update(parts["test"])
        trace = record["validation"]
        assert [r["alpha"] for r in trace] == [0, 0.125, 0.25, 0.5, 1]
        assert len(record["validation_teacher"]) == 12
        for step in trace:
            check_prefixes(
                step["tokens"], record["validation_teacher"], step["prefixes"]
            )
        viable = [r for r in trace if r["top100"] >= trace[0]["top100"]]
        guarded = [r for r in viable if sum(r["prefixes"]) >= sum(trace[0]["prefixes"])]
        alphas = record["alphas"]
        assert alphas["baseline"] == 0
        for name, options in (("corpus", viable), ("gated", guarded)):
            assert (
                alphas[name]
                == max(options, key=lambda r: (r["agreement"], -r["kl"], -r["alpha"]))[
                    "alpha"
                ]
            )
        fit = record["fit"]
        assert (
            fit["selected"] == min(fit["validation"], key=lambda r: r["mse"])["penalty"]
        )
        labels, actual = record["teacher_ids"], record["actual"]
        assert len(labels) == len(actual) == 384
        assert len(record["test_teacher"]) == 24
        base_gen = record["results"]["0.0"]["generation"]
        for name, alpha in alphas.items():
            arm = record["results"][str(alpha)]
            gen = arm["generation"]
            assert gen["cache_bytes"] == base_gen["cache_bytes"]
            assert 0 <= gen["cache_matches"] <= 24 * 6
            check_prefixes(gen["tokens"], record["test_teacher"], gen["prefixes"])
            assert len(arm["ids"]) == len(arm["rank"]) == 384
            row[f"{name}_alpha"] = alpha
            row[f"{name}_prefix"] = mean(gen["prefixes"])
            row[f"{name}_first"] = mean(p > 0 for p in gen["prefixes"])
            row[f"{name}_complete"] = mean(p == 6 for p in gen["prefixes"])
            row[f"{name}_cache_matches"] = gen["cache_matches"]
            row[f"{name}_agreement"] = mean(
                x == y for x, y in zip(arm["ids"], labels, strict=True)
            )
            row[f"{name}_accuracy"] = mean(
                x == y for x, y in zip(arm["ids"], actual, strict=True)
            )
            row[f"{name}_top100"] = mean(r <= 100 for r in arm["rank"])
            row[f"{name}_kl"] = arm["kl"]
            row[f"{name}_nll"] = arm["nll"]
        corpus = record["results"][str(alphas["corpus"])]["generation"]["prefixes"]
        gated = record["results"][str(alphas["gated"])]["generation"]["prefixes"]
        row["gated_prefix_improved_prompts"] = sum(
            a > b for a, b in zip(gated, corpus, strict=True)
        )
        row["gated_prefix_regressed_prompts"] = sum(
            a < b for a, b in zip(gated, corpus, strict=True)
        )
        for metric in ("prefix", "first", "agreement", "top100"):
            row[f"gated_minus_corpus_{metric}"] = (
                row[f"gated_{metric}"] - row[f"corpus_{metric}"]
            )
            row[f"gated_minus_baseline_{metric}"] = (
                row[f"gated_{metric}"] - row[f"baseline_{metric}"]
            )
        rows.append(row)
    write_summary(root, "paired", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("prior", type=Path)
    args = parser.parse_args()
    verify(args.root, args.prior)
