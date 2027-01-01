"""Verify nested schedules and paired GPT-2 exposure effects."""

import argparse
import json
from itertools import combinations
from pathlib import Path
from statistics import mean

from .verify_gpt2_data import write_summary
from .verify_gpt2_generation_gate import check_prefixes


def verify(root, prior, diversity=False):
    prior_test = {
        h
        for file in prior.glob("3[01]*.json")
        for h in json.loads(file.read_text())["windows"]["test"]
    }
    rows, seen = [], set()
    digest = None
    start = 3201 if diversity else 3101
    groups = ("repeat", "novel") if diversity else ("pool32", "pool128")
    for seed in range(start, start + 5):
        rec = json.loads((root / f"{seed}.json").read_text())
        assert rec["seed"] == seed
        digest = digest or rec["checkpoint"]
        assert rec["checkpoint"] == digest
        parts = rec["windows"]
        assert [len(parts[x]) for x in ("train", "validation", "test")] == [128, 12, 24]
        assert all(not set(a) & set(b) for a, b in combinations(parts.values(), 2))
        tests = set(parts["test"])
        row = dict(
            seed=seed,
            prior_test_overlap=len(tests & prior_test),
            within_study_overlap=len(tests & seen),
        )
        seen.update(tests)
        arms = rec["results"]
        assert set(arms) == {
            "baseline",
            *(f"{g}_steps{n}" for g in groups for n in (12, 24)),
        }
        zero = arms[f"{groups[0]}_steps12"]["fit"]["validation"][0]
        for group in groups:
            short = arms[f"{group}_steps12"]["fit"]
            long = arms[f"{group}_steps24"]["fit"]
            assert short["draws"] == long["draws"][:12]
            assert short["validation"] == long["validation"][:5]
        if diversity:
            re, no = (arms[f"{g}_steps24"]["fit"]["draws"] for g in groups)
            assert re[:12] == no[:12]
            first = {i for batch in re[:12] for i in batch}
            repeat = {i for batch in re[12:] for i in batch}
            novel = {i for batch in no[12:] for i in batch}
            assert (
                len(first) == len(novel) == 24 and first == repeat and not first & novel
            )
            assert len({parts["train"][i] for i in first | novel}) == 48
            early_a, early_b = (arms[f"{g}_steps12"] for g in groups)
            assert early_a["fit"]["validation"] == early_b["fit"]["validation"]
            assert early_a["fit"]["selected"] == early_b["fit"]["selected"]
            assert all(early_a[x] == early_b[x] for x in ("ids", "rank", "generation"))
        for name, arm in arms.items():
            if name != "baseline":
                group, n = name.split("_steps")
                budget = int(n)
                pool = 128 if diversity else int(group.removeprefix("pool"))
                fit = arm["fit"]
                trace = fit["validation"]
                draws = fit["draws"]
                assert trace[0] == zero and [x["step"] for x in trace] == list(
                    range(0, budget + 1, 3)
                )
                assert fit["trainable_parameters"] == 393216 and len(draws) == budget
                assert all(
                    len(pair) == 2 and all(0 <= i < pool for i in pair)
                    for pair in draws
                )
                chosen = max(
                    (x for x in trace if x["kl"] <= zero["kl"]),
                    key=lambda r: (r["agreement"], -r["kl"], -r["step"]),
                )
                assert fit["selected"] == chosen["step"]
                row[f"{name}_selected"] = fit["selected"]
                row[f"{name}_sampled_windows"] = len(
                    {i for pair in draws for i in pair}
                )
                row[f"{name}_selected_windows"] = len(
                    {i for pair in draws[: fit["selected"]] for i in pair}
                )
                row[f"{name}_seconds"] = fit["seconds"]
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
            for key in ("kl", "nll", "hidden_mse"):
                row[f"{name}_{key}"] = arm[key]
            for group, samples in arm["generation"].items():
                values, cache = [], 0
                for got, ref, base in zip(
                    samples,
                    rec["expected"][group],
                    arms["baseline"]["generation"][group],
                    strict=True,
                ):
                    check_prefixes(got["tokens"], ref, got["prefixes"])
                    assert got["cache_bytes"] == base["cache_bytes"]
                    values.extend(got["prefixes"])
                    cache += got["cache_matches"]
                assert len(values) == (24 if group == "wiki" else 5)
                row[f"{name}_{group}_prefix"] = mean(values)
                row[f"{name}_{group}_cache_matches"] = cache
        for key in ("agreement", "top100", "kl", "nll", "wiki_prefix", "hand_prefix"):
            group_a, group_b = groups
            d12 = row[f"{group_b}_steps12_{key}"] - row[f"{group_a}_steps12_{key}"]
            d24 = row[f"{group_b}_steps24_{key}"] - row[f"{group_a}_steps24_{key}"]
            if diversity:
                row[f"novel_minus_repeat_{key}"] = d24
                for group in groups:
                    row[f"long_minus_short_{group}_{key}"] = (
                        row[f"{group}_steps24_{key}"] - row[f"{group}_steps12_{key}"]
                    )
            else:
                for group in groups:
                    row[f"steps_effect_{group}_{key}"] = (
                        row[f"{group}_steps24_{key}"] - row[f"{group}_steps12_{key}"]
                    )
                row[f"pool_effect_steps12_{key}"] = d12
                row[f"pool_effect_steps24_{key}"] = d24
                row[f"interaction_{key}"] = d24 - d12
        rows.append(row)
    write_summary(root, "paired", rows)
    return rows


def plot(root, rows, diversity=False):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), layout="constrained", sharey=True)
    panels = (
        (("repeat", "Repeat the first 24 windows"), ("novel", "Use 24 new windows"))
        if diversity
        else (
            ("pool32", "32 training windows available"),
            ("pool128", "128 training windows available"),
        )
    )
    for (group, title), ax in zip(panels, axes, strict=True):
        for row in rows:
            values = [100 * row[f"{group}_steps{n}_agreement"] for n in (12, 24)]
            ax.plot((12, 24), values, "o-", alpha=0.7)
        ax.set(
            title=title,
            xticks=(12, 24),
            xlabel="Update budget",
        )
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Teacher Top-1 agreement (%)")
    fig.savefig(root / "exposure.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("--diversity", action="store_true")
    args = parser.parse_args()
    plot(args.root, verify(args.root, args.prior, args.diversity), args.diversity)
