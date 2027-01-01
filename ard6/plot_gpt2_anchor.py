"""Plot paired fidelity and greedy divergence for the endpoint experiment."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(root, previous):
    with (root / "metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    for row in rows:
        values = [100 * float(row[f"{k}_agreement"]) for k in ("control", "anchor")]
        axes[0].plot([0, 1], values, "o-", alpha=0.7)
    axes[0].set(
        xticks=[0, 1],
        xticklabels=["Averaged pairs", "Frozen endpoints"],
        ylabel="Teacher-forced Top-1 agreement (%)",
    )
    for base, label in ((previous, "Averaged pairs"), (root, "Frozen endpoints")):
        prefixes = np.array(
            [
                g["prefix"]
                for s in range(1701, 1706)
                for g in json.loads((base / f"{s}.json").read_text())["generation"]
            ]
        )
        axes[1].step(
            range(9),
            [100 * (prefixes >= k).mean() for k in range(9)],
            where="post",
            label=label,
        )
    axes[1].set(
        xlabel="Generated tokens",
        ylabel="Continuations matching teacher (%)",
        xticks=range(9),
    )
    axes[1].legend(frameon=False)
    for axis in axes:
        axis.grid(axis="y", alpha=0.25)
    fig.savefig(root / "paired.png", dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("previous", type=Path)
    args = parser.parse_args()
    plot(args.root, args.previous)
