"""Audit prompt sensitivity results and paired fixed-gain effects."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from .verify_gpt2_data import write_summary
from .verify_gpt2_generation_gate import check_prefixes


GROUPS = (
    "wiki4",
    "wiki8",
    "wiki16",
    "prompt1",
    "prompt2",
    "prompt3",
    "prompt4",
    "prompt5",
)


def verify(root, fits):
    rows = []
    seen = set()
    for seed in range(2401, 2406):
        new = json.loads((root / f"{seed}.json").read_text())
        raw = (fits / f"{seed}.json").read_bytes()
        old = json.loads(raw)
        assert new["seed"] == old["seed"] == seed
        assert new["checkpoint"] == old["checkpoint"] and new["alphas"] == old["alphas"]
        assert new["fit_sha256"] == hashlib.sha256(raw).hexdigest()
        hashes = set(new["corpus_hashes"])
        assert len(new["corpus_hashes"]) == 16
        assert not hashes & {h for xs in old["windows"].values() for h in xs}
        row = dict(seed=seed, prior_probe_window_overlap=len(seen & hashes))
        seen.update(hashes)
        assert set(new["results"]) == set(GROUPS)
        shortest = new["results"]["wiki4"]["teacher"][0]
        for n in (8, 16):
            reference = new["results"][f"wiki{n}"]["teacher"][0]
            row[f"teacher_first_unchanged_at{n}"] = mean(
                a[0] == b[0] for a, b in zip(shortest, reference, strict=True)
            )
        for name, alpha in new["alphas"].items():
            hand = []
            for group in GROUPS:
                batch = new["results"][group]
                actual = batch["results"][str(alpha)]
                base = batch["results"]["0.0"]
                values = []
                for got, expected, baseline, length in zip(
                    actual, batch["teacher"], base, batch["lengths"], strict=True
                ):
                    check_prefixes(got["tokens"], expected, got["prefixes"])
                    assert 0 <= got["cache_matches"] <= 6 * len(expected)
                    assert got["cache_bytes"] == baseline["cache_bytes"]
                    assert length > 0
                    values.extend(got["prefixes"])
                if group.startswith("wiki"):
                    assert batch["lengths"] == [int(group[4:])] and len(values) == 16
                else:
                    assert len(values) == 4 and len(actual) == 4
                    hand.extend(values)
                row[f"{name}_{group}_prefix"] = mean(values)
                row[f"{name}_{group}_first"] = mean(v > 0 for v in values)
                row[f"{name}_{group}_cache_matches"] = sum(
                    got["cache_matches"] for got in actual
                )
            row[f"{name}_hand_prefix"] = mean(hand)
            row[f"{name}_hand_legacy_prefix"] = mean(hand[::4])
            row[f"{name}_hand_other_prefix"] = mean(
                v for i, v in enumerate(hand) if i % 4
            )
            row[f"{name}_hand_first"] = mean(v > 0 for v in hand)
        for family in (*GROUPS, "hand", "hand_legacy", "hand_other"):
            for arm in ("corpus", "gated"):
                row[f"{arm}_minus_baseline_{family}"] = (
                    row[f"{arm}_{family}_prefix"] - row[f"baseline_{family}_prefix"]
                )
        for arm in ("corpus", "gated"):
            for n in (8, 16):
                row[f"{arm}_length{n}_interaction"] = (
                    row[f"{arm}_minus_baseline_wiki{n}"]
                    - row[f"{arm}_minus_baseline_wiki4"]
                )
        rows.append(row)
    write_summary(root, "paired", rows)
    return rows


def plot(root, rows):
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(6.5, 3.7), layout="constrained")
    lengths = (4, 8, 16)
    for index, row in enumerate(rows):
        axis.plot(
            lengths,
            [row[f"corpus_minus_baseline_wiki{n}"] for n in lengths],
            "o-",
            alpha=0.5,
            label="Per split" if index == 0 else None,
        )
    axis.plot(
        lengths,
        [mean(r[f"corpus_minus_baseline_wiki{n}"] for r in rows) for n in lengths],
        "o-",
        color="black",
        linewidth=2,
        label="Mean",
    )
    axis.axhline(0, color="0.6", linewidth=1)
    axis.set(
        xticks=lengths,
        xlabel="Prompt length (tokens)",
        ylabel="Change in matching greedy prefix (tokens)",
    )
    axis.legend(frameon=False)
    fig.savefig(root / "context-interaction.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("fits", type=Path)
    args = parser.parse_args()
    plot(args.root, verify(args.root, args.fits))
