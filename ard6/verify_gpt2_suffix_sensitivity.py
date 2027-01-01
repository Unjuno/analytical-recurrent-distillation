"""Audit and summarize held-out GPT-2 suffix interventions."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

from .verify_gpt2_data import write_summary

MODES = ("baseline", "swap", "parallel", "equal_norm", "equal_error")


def verify(root, archive):
    seen = set()
    for study in ("global-trajectory", "checkpoint-control", "latest-boundary"):
        files = sorted((archive / f"p7-gpt2-{study}").glob("[0-9]*.json"))
        assert len(files) == 5
        for path in files:
            seen.update(json.loads(path.read_text())["windows"]["test"])

    rows = []
    digest = None
    for seed in range(3801, 3806):
        rec = json.loads((root / f"{seed}.json").read_text())
        assert rec["seed"] == seed
        digest = digest or rec["checkpoint"]
        assert rec["checkpoint"] == digest
        hashes = set(rec["hashes"])
        assert len(hashes) == 24 and not hashes & seen
        seen.update(hashes)
        decisions = rec["decisions"]
        assert len(decisions) == 24
        misses = [d for d in decisions if d["teacher_winner"] != d["baseline_winner"]]
        matched = [d for d in misses if d["matched_error_eligible"]]
        for d in decisions:
            assert d["state_mse"] > 0 and 0 <= d["parallel_fraction"] <= 1
            assert all(np.isfinite(v) for v in d.values())
        assert all(d["baseline_margin"] <= 0 for d in misses)
        row = {
            "seed": seed,
            "misses": len(misses),
            "eligible_misses": len(matched),
            "parallel_fraction": mean(d["parallel_fraction"] for d in misses),
            "primary_margin_contrast": mean(
                d["parallel_margin"] - d["equal_norm_margin"] for d in misses
            ),
            "equal_error_margin_contrast": mean(
                d["parallel_margin"] - d["equal_error_margin"] for d in matched
            ),
        }
        changes = np.array([d["swap_margin"] - d["baseline_margin"] for d in decisions])
        for key in ("linear_margin_change", "state_mse"):
            predictor = [d[key] for d in decisions]
            row[f"{key}_correlation"] = np.corrcoef(predictor, changes)[0, 1]
        for mode in MODES:
            sample = matched if mode == "equal_error" else misses
            row[f"{mode}_margin_gain"] = mean(
                d[f"{mode}_margin"] - d["baseline_margin"] for d in sample
            )
            row[f"{mode}_agreement"] = mean(
                d[f"{mode}_winner"] == d["teacher_winner"] for d in decisions
            )
            row[f"{mode}_recovery"] = mean(
                d[f"{mode}_winner"] == d["teacher_winner"] for d in sample
            )
        row["parallel_minus_equal_norm_agreement"] = (
            row["parallel_agreement"] - row["equal_norm_agreement"]
        )
        rows.append(row)
    write_summary(root, "paired", rows)
    return rows


def plot(root, rows):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.8), layout="constrained")
    names = ("equal_norm", "parallel", "swap")
    labels = ("Equal norm", "Gradient", "Full swap")
    for row in rows:
        axes[0].plot(labels, [row[f"{n}_margin_gain"] for n in names], "o-", alpha=0.6)
        axes[1].plot(
            labels, [100 * row[f"{n}_recovery"] for n in names], "o-", alpha=0.6
        )
    axes[0].set_ylabel("Fixed-pair margin change (logits)")
    axes[1].set_ylabel("Recovered initial teacher misses (%)")
    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
    fig.savefig(root / "suffix.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    plot(args.root, verify(args.root, args.archive))
