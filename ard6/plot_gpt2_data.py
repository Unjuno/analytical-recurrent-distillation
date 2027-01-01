"""Plot paired GPT-2 window-pool effects on original and fresh holdouts."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def plot(root):
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.4), layout="constrained")
    for group, row in (("paired", axes[0]), ("new-windows", axes[1])):
        with (root / f"{group}.csv").open() as stream:
            samples = list(csv.DictReader(stream))
        for ax, key, label, scale in zip(
            row,
            ("agreement", "nll", "kl"),
            ("Teacher Top-1 agreement (%)", "Next-token NLL", "Teacher-to-student KL"),
            (100, 1, 1),
        ):
            for sample in samples:
                ax.plot(
                    [0, 1],
                    [
                        float(sample[f"{name}_{key}"]) * scale
                        for name in ("small", "large")
                    ],
                    "o-",
                    alpha=0.65,
                )
            ax.set(
                xticks=[0, 1],
                xticklabels=["32 windows", "128 windows"],
                title=label,
                ylabel=(
                    "Matched training seeds"
                    if group == "paired"
                    else "Fresh holdouts, seed 1701"
                )
                if ax is row[0]
                else None,
            )
            ax.grid(axis="y", alpha=0.25)
    fig.savefig(root / "data-budget.png", dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    plot(parser.parse_args().root)
