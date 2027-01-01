"""Audit a matched GPT-2 continuation trajectory and summarize held-out outcomes."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def verify(root, previous):
    rows = []
    curves = []
    for seed in range(1701, 1706):
        extended = json.loads((root / f"{seed}.json").read_text())
        short = json.loads((previous / f"{seed}.json").read_text())
        assert extended["steps"] == 48 and short.get("steps", 12) == 12
        assert (
            extended["calls"] == short["calls"] == 6
            and extended["anchored"]
            and short["anchored"]
        )
        np.testing.assert_array_equal(
            extended["local"]["token_top1"], short["local"]["token_top1"]
        )
        long_curve = extended["training"]["validation"]
        short_curve = short["training"]["validation"]
        first = [point for point in long_curve if point["step"] <= 12]
        for key in ("step", "kl_temperature_2", "agreement"):
            np.testing.assert_allclose(
                [p[key] for p in first],
                [p[key] for p in short_curve],
                atol=1e-7,
                rtol=1e-5,
            )
        selected = min(long_curve, key=lambda p: p["kl_temperature_2"])["step"]
        assert selected == extended["training"]["selected_step"]
        row = {"seed": seed, "selected_step": selected}
        for label, result in (("short", short), ("extended", extended)):
            for metric in ("agreement", "nll", "kl", "weight_parameters"):
                row[f"{label}_{metric}"] = result["trained"][metric]
            for new, old in zip(result["generation"], short["generation"], strict=True):
                assert new["teacher_tokens"] == old["teacher_tokens"]
                expected = next(
                    (
                        i
                        for i, (a, b) in enumerate(
                            zip(new["tokens"], new["teacher_tokens"])
                        )
                        if a != b
                    ),
                    8,
                )
                assert new["prefix"] == expected
            row[f"{label}_prefix"] = np.mean(
                [g["prefix"] for g in result["generation"]]
            )
            row[f"{label}_cache_matches"] = sum(
                g["cache_agreement"] for g in result["generation"]
            )
        for metric in ("agreement", "kl", "nll", "prefix"):
            row[f"delta_{metric}"] = row[f"extended_{metric}"] - row[f"short_{metric}"]
        rows.append(row)
        curves.append(long_curve)
    with (root / "metrics.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (root / "summary.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["metric", "mean", "median", "min", "max", "lo95", "hi95"])
        for key in list(rows[0])[1:]:
            v = np.array([r[key] for r in rows])
            m = v.mean()
            half = 2.776445 * v.std(ddof=1) / np.sqrt(len(v))
            writer.writerow([key, m, np.median(v), min(v), max(v), m - half, m + half])
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), layout="constrained")
    for ax, key, label, scale in zip(
        axes,
        ("kl_temperature_2", "agreement"),
        ("Validation KL, temperature 2", "Validation teacher Top-1 (%)"),
        (1, 100),
    ):
        for curve in curves:
            ax.plot(
                [r["step"] for r in curve],
                [scale * r[key] for r in curve],
                ".-",
                alpha=0.65,
            )
        ax.axvline(12, color="gray", linestyle="--", label="Prior limit")
        ax.set(xlabel="Updates", ylabel=label)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False)
    fig.savefig(root / "validation.png", dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("previous", type=Path)
    args = parser.parse_args()
    verify(args.root, args.previous)
