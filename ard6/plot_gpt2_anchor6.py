"""Plot paired held-out quality across three compressed GPT-2 configurations."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def plot(root):
    with (root / "metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
    models = ("averaged6", "anchor6", "anchor8")
    labels = ("6 calls\nAveraged", "6 calls\nAnchored", "8 calls\nAnchored")
    for ax, metric, title, scale in zip(
        axes,
        ("agreement", "nll", "kl"),
        ("Teacher Top-1 agreement (%)", "Next-token NLL", "Teacher-to-student KL"),
        (100, 1, 1),
    ):
        for row in rows:
            ax.plot(
                range(3),
                [float(row[f"{model}_{metric}"]) * scale for model in models],
                "o-",
                alpha=0.7,
            )
        ax.set(xticks=range(3), xticklabels=labels, title=title)
        ax.grid(axis="y", alpha=0.25)
    fig.savefig(root / "paired.png", dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    plot(parser.parse_args().root)
