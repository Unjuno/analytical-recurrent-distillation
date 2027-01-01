"""Audit KL-constrained checkpoint selection and paired readout fidelity."""

import argparse
import json
from itertools import combinations
from pathlib import Path
from statistics import mean

from .verify_gpt2_data import write_summary
from .verify_gpt2_generation_gate import check_prefixes


def verify(root, prior, ranking=False):
    prior_test = {
        x
        for file in prior.glob("2[78]*.json")
        for x in json.loads(file.read_text())["windows"]["test"]
    }
    rows, seen = [], set()
    digest = None
    start_seed = 2901 if ranking else 2801
    conditions = ("soft", "ranked") if ranking else ("standard", "small")
    differences = (
        (("ranked", "soft"), ("ranked", "ridge"), ("soft", "ridge"))
        if ranking
        else (("small", "standard"), ("guarded", "small"), ("guarded", "ridge"))
    )
    for seed in range(start_seed, start_seed + 5):
        rec = json.loads((root / f"{seed}.json").read_text())
        assert rec["seed"] == seed
        digest = digest or rec["checkpoint"]
        assert rec["checkpoint"] == digest
        parts = rec["windows"]
        assert [len(parts[x]) for x in ("train", "validation", "test")] == [64, 12, 24]
        assert not any(set(a) & set(b) for a, b in combinations(parts.values(), 2))
        test_set = set(parts["test"])
        row = dict(
            seed=seed,
            prior_test_overlap=len(test_set & prior_test),
            within_study_overlap=len(test_set & seen),
        )
        seen.update(test_set)
        traces = rec["validation"]
        assert set(traces) == set(conditions)
        assert traces[conditions[0]][0] == traces[conditions[1]][0]
        for trace in traces.values():
            assert [r["step"] for r in trace] == [0, 3, 6, 9, 12]
        arms = rec["results"]
        assert set(arms) == (
            {"ridge", "soft", "ranked"}
            if ranking
            else {"ridge", "standard", "small", "guarded"}
        )
        for name, arm in arms.items():
            if name != "ridge":
                trace = traces["small" if name == "guarded" else name]
                guard = ranking or name == "guarded"
                eligible = [r for r in trace if not guard or r["kl"] <= trace[0]["kl"]]
                chosen = max(
                    eligible, key=lambda r: (r["agreement"], -r["kl"], -r["step"])
                )
                assert arm["selected"] == chosen["step"]
                row[f"{name}_selected"] = chosen["step"]
                row[f"{name}_validation_kl_delta"] = chosen["kl"] - trace[0]["kl"]
                if chosen["step"] == 0:
                    assert arm["ids"] == arms["ridge"]["ids"]
            assert (
                len(arm["ids"])
                == len(arm["rank"])
                == len(rec["teacher"])
                == len(rec["actual"])
                == 384
            )
            row[f"{name}_agreement"] = mean(
                a == b for a, b in zip(arm["ids"], rec["teacher"], strict=True)
            )
            row[f"{name}_accuracy"] = mean(
                a == b for a, b in zip(arm["ids"], rec["actual"], strict=True)
            )
            row[f"{name}_top100"] = mean(r <= 100 for r in arm["rank"])
            for k in ("kl", "nll", "hidden_mse"):
                row[f"{name}_{k}"] = arm[k]
            for group, samples in arm["generation"].items():
                values = []
                cache = 0
                for got, target, ridge in zip(
                    samples,
                    rec["expected"][group],
                    arms["ridge"]["generation"][group],
                    strict=True,
                ):
                    check_prefixes(got["tokens"], target, got["prefixes"])
                    assert got["cache_bytes"] == ridge["cache_bytes"]
                    values.extend(got["prefixes"])
                    cache += got["cache_matches"]
                assert len(values) == (24 if group == "wiki" else 5)
                row[f"{name}_{group}_prefix"] = mean(values)
                row[f"{name}_{group}_cache_matches"] = cache
        for metric in (
            "agreement",
            "top100",
            "kl",
            "nll",
            "wiki_prefix",
            "hand_prefix",
        ):
            for a, b in differences:
                row[f"{a}_minus_{b}_{metric}"] = (
                    row[f"{a}_{metric}"] - row[f"{b}_{metric}"]
                )
        if ranking:
            soft, ranked = arms["soft"], arms["ranked"]
            comparisons = list(
                zip(
                    soft["ids"],
                    ranked["ids"],
                    rec["teacher"],
                    soft["rank"],
                    strict=True,
                )
            )
            row["ranked_rescues"] = sum(a != y and b == y for a, b, y, _ in comparisons)
            row["ranked_breaks"] = sum(a == y and b != y for a, b, y, _ in comparisons)
            row["ranked_rescues_from_soft_top100"] = sum(
                a != y and b == y and rank <= 100 for a, b, y, rank in comparisons
            )
        rows.append(row)
    write_summary(root, "paired", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("--ranking", action="store_true")
    args = parser.parse_args()
    verify(args.root, args.prior, args.ranking)
