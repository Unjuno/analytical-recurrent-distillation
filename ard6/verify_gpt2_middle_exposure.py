"""Verify nested schedules and paired GPT-2 exposure effects."""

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
        for file in prior.glob("30*.json")
        for h in json.loads(file.read_text())["windows"]["test"]
    }
    rows, seen = [], set()
    digest = None
    for seed in range(3101, 3106):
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
            "pool32_steps12",
            "pool32_steps24",
            "pool128_steps12",
            "pool128_steps24",
        }
        zero = arms["pool32_steps12"]["fit"]["validation"][0]
        for size in (32, 128):
            short = arms[f"pool{size}_steps12"]["fit"]
            long = arms[f"pool{size}_steps24"]["fit"]
            assert short["draws"] == long["draws"][:12]
            assert short["validation"] == long["validation"][:5]
        for name, arm in arms.items():
            if name != "baseline":
                pool, budget = map(int, name.removeprefix("pool").split("_steps"))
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
            d12 = row[f"pool128_steps12_{key}"] - row[f"pool32_steps12_{key}"]
            d24 = row[f"pool128_steps24_{key}"] - row[f"pool32_steps24_{key}"]
            for size in (32, 128):
                row[f"steps_effect_pool{size}_{key}"] = (
                    row[f"pool{size}_steps24_{key}"] - row[f"pool{size}_steps12_{key}"]
                )
            row[f"pool_effect_steps12_{key}"] = d12
            row[f"pool_effect_steps24_{key}"] = d24
            row[f"interaction_{key}"] = d24 - d12
        rows.append(row)
    write_summary(root, "paired", rows)
    return rows


def plot(root, rows):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), layout="constrained", sharey=True)
    for pool, ax in zip((32, 128), axes, strict=True):
        for row in rows:
            values = [100 * row[f"pool{pool}_steps{n}_agreement"] for n in (12, 24)]
            ax.plot((12, 24), values, "o-", alpha=0.7)
        ax.set(
            title=f"{pool} training windows available",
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
    args = parser.parse_args()
    plot(args.root, verify(args.root, args.prior))
