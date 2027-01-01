"""Verify equal parameter budgets and measure update-placement effects."""

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path
from statistics import mean

from .verify_gpt2_data import write_summary
from .verify_gpt2_generation_gate import check_prefixes


def verify(root, prior, split=False):
    previous = {
        h
        for p in prior.glob("29*.json")
        for h in json.loads(p.read_text())["windows"]["test"]
    }
    rows, seen = [], set()
    digest = None
    for seed in range(3001, 3006):
        rec = json.loads((root / f"{seed}.json").read_text())
        assert rec["seed"] == seed
        digest = digest or rec["checkpoint"]
        assert rec["checkpoint"] == digest
        parts = rec["windows"]
        assert [len(parts[x]) for x in ("train", "validation", "test")] == [64, 12, 24]
        assert not any(set(a) & set(b) for a, b in combinations(parts.values(), 2))
        tests = set(parts["test"])
        row = dict(
            seed=seed,
            previous_overlap=len(previous & tests),
            within_study_overlap=len(seen & tests),
        )
        seen.update(tests)
        arms = rec["results"]
        comparisons = (
            ("middle", "readout"),
            ("middle", "baseline"),
            ("readout", "baseline"),
        )
        if split:
            raw = (prior / f"{seed}.json").read_bytes()
            original = json.loads(raw)
            assert rec["control_sha256"] == hashlib.sha256(raw).hexdigest()
            for key in (
                "seed",
                "checkpoint",
                "windows",
                "teacher",
                "actual",
                "expected",
            ):
                assert rec[key] == original[key]
            assert set(arms) == {"split"}
            arms = original["results"] | arms
            assert (
                arms["split"]["fit"]["validation"][0]
                == arms["readout"]["fit"]["validation"][0]
            )
            comparisons = (
                ("split", "readout"),
                ("split", "middle"),
                ("split", "baseline"),
            )
        assert set(arms) == (
            {"baseline", "readout", "middle", "split"}
            if split
            else {"baseline", "readout", "middle"}
        )
        assert (
            arms["readout"]["fit"]["validation"][0]
            == arms["middle"]["fit"]["validation"][0]
        )
        labels, actual = rec["teacher"], rec["actual"]
        assert len(labels) == len(actual) == 384
        for name, arm in arms.items():
            if name != "baseline":
                fit = arm["fit"]
                trace = fit["validation"]
                assert [x["step"] for x in trace] == [0, 3, 6, 9, 12]
                assert fit["trainable_parameters"] == 393216
                eligible = [x for x in trace if x["kl"] <= trace[0]["kl"]]
                assert (
                    fit["selected"]
                    == max(
                        eligible, key=lambda r: (r["agreement"], -r["kl"], -r["step"])
                    )["step"]
                )
                row[f"{name}_step"] = fit["selected"]
                row[f"{name}_seconds"] = fit["seconds"]
            assert len(arm["ids"]) == len(arm["rank"]) == 384
            row[f"{name}_agreement"] = mean(
                a == b for a, b in zip(arm["ids"], labels, strict=True)
            )
            row[f"{name}_accuracy"] = mean(
                a == b for a, b in zip(arm["ids"], actual, strict=True)
            )
            row[f"{name}_top100"] = mean(r <= 100 for r in arm["rank"])
            for key in ("kl", "nll", "hidden_mse"):
                row[f"{name}_{key}"] = arm[key]
            for group, samples in arm["generation"].items():
                values, matches = [], 0
                for s, ref, control in zip(
                    samples,
                    rec["expected"][group],
                    arms["baseline"]["generation"][group],
                    strict=True,
                ):
                    check_prefixes(s["tokens"], ref, s["prefixes"])
                    assert s["cache_bytes"] == control["cache_bytes"]
                    values.extend(s["prefixes"])
                    matches += s["cache_matches"]
                assert len(values) == (24 if group == "wiki" else 5)
                row[f"{name}_{group}_prefix"] = mean(values)
                row[f"{name}_{group}_cache_matches"] = matches
        for metric in (
            "agreement",
            "top100",
            "kl",
            "nll",
            "wiki_prefix",
            "hand_prefix",
        ):
            for a, b in comparisons:
                row[f"{a}_minus_{b}_{metric}"] = (
                    row[f"{a}_{metric}"] - row[f"{b}_{metric}"]
                )
        rows.append(row)
    write_summary(root, "paired", rows)
    return rows


def plot_split(root, rows):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), layout="constrained")
    for axis, (metric, label) in zip(
        axes,
        (("agreement", "Teacher Top-1 (%)"), ("top100", "Teacher in Top-100 (%)")),
        strict=True,
    ):
        for row in rows:
            values = [
                100 * row[f"{arm}_{metric}"]
                for arm in ("baseline", "readout", "middle", "split")
            ]
            axis.plot(range(4), values, "o-", alpha=0.7)
        axis.set(
            xticks=range(4),
            xticklabels=["Frozen", "Readout", "Middle", "Split"],
            ylabel=label,
        )
        axis.grid(axis="y", alpha=0.25)
    fig.savefig(root / "paired-placement.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("--split", action="store_true")
    args = parser.parse_args()
    rows = verify(args.root, args.prior, args.split)
    if args.split:
        plot_split(args.root, rows)
