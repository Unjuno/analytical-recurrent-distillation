"""Show paired test fidelity and greedy generation survival."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(root, prior):
    with (root / "metrics.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["metric"] == "agreement"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    for model, color, offset in (
        ("untied", "#2455a4", -0.05),
        ("shared", "#a23a35", 0.05),
    ):
        for idx, row in enumerate(r for r in rows if r["model"] == model):
            axes[0].plot(
                [offset, 1 + offset],
                [100 * float(row[k]) for k in ("local", "end_to_end")],
                "o-",
                color=color,
                alpha=0.7,
                label=model.capitalize() if idx == 0 else None,
            )
        for directory, key, style, label in (
            (prior, "scores", "--", "Local"),
            (root, "results", "-", "End-to-end"),
        ):
            prefixes = [
                g["prefix"]
                for seed in range(1701, 1706)
                for g in json.loads((directory / f"{seed}.json").read_text())[key][
                    model
                ]["generation"]
            ]
            axis = axes[1]
            axis.step(
                range(9),
                [np.mean(np.array(prefixes) >= k) * 100 for k in range(9)],
                where="post",
                linestyle=style,
                color=color,
                label=f"{model.capitalize()}, {label}",
            )
    axes[0].set_xticks([0, 1], ["Local", "End-to-end"])
    axes[0].set_ylabel("Teacher-forced Top-1 agreement (%)")
    axes[0].legend(frameon=False)
    axes[1].set(
        xlabel="Generated tokens",
        ylabel="Prompts still matching teacher (%)",
        xticks=range(9),
    )
    axes[1].legend(frameon=False, fontsize=8)
    for axis in axes:
        axis.grid(axis="y", alpha=0.25)
    fig.savefig(root / "paired.png", dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("prior", type=Path)
    args = parser.parse_args()
    plot(args.root, args.prior)
