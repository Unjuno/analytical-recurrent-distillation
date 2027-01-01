"""Plot held-out Top-1 and greedy-prefix changes across paired optimizer seeds."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def plot(root):
    with (root / "metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    panels = (
        (
            "corpus_agreement",
            "Original test windows",
            "Teacher Top-1 agreement (%)",
            100,
        ),
        (
            "rollout_suffix_agreement",
            "Generated suffix positions",
            "Teacher Top-1 agreement (%)",
            100,
        ),
        ("prefix", "Free generation", "Mean matching prefix (tokens)", 1),
    )
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.7), layout="constrained")
    for ax, (key, title, ylabel, factor) in zip(axes, panels):
        for row in rows:
            ax.plot(
                [0, 1],
                [factor * float(row[f"{arm}_{key}"]) for arm in ("corpus", "rollout")],
                "o-",
                alpha=0.7,
            )
        ax.set(
            xticks=(0, 1),
            xticklabels=("Corpus", "Student rollouts"),
            ylabel=ylabel,
            title=title,
        )
        ax.grid(axis="y", alpha=0.25)
    fig.savefig(root / "paired.png", dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    plot(parser.parse_args().root)
