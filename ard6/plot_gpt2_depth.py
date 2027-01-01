"""Plot held-out agreement and fixed-prefix CPU speed as depth changes."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def plot(quality, resources):
    with (quality / "metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    with (resources / "summary.csv").open() as stream:
        bench = list(csv.DictReader(stream))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    for row in rows:
        axes[0].plot(
            (6, 8),
            [100 * float(row[f"depth{d}_agreement"]) for d in (6, 8)],
            "o-",
            alpha=0.7,
        )
    axes[0].set(
        xlabel="Shared block calls",
        ylabel="Held-out teacher Top-1 agreement (%)",
        xticks=[6, 8],
    )
    colors = {"prefill": "#2455a4", "cached_token": "#a23a35"}
    for model, style in (("shared6", "--"), ("shared8", "-")):
        for mode in ("prefill", "cached_token"):
            data = [r for r in bench if r["model"] == model and r["operation"] == mode]
            label = f"{model[-1]} calls, {'prefill' if mode == 'prefill' else 'cached decode'}"
            axes[1].plot(
                [int(r["batch"]) for r in data],
                [float(r["speedup"]) for r in data],
                linestyle=style,
                marker="o",
                color=colors[mode],
                label=label,
            )
    axes[1].axhline(1, color="gray", linewidth=1)
    axes[1].set(
        xscale="log",
        xlabel="Batch size",
        ylabel="Teacher latency / student latency",
        xticks=[1, 8, 32, 128],
    )
    axes[1].set_xticklabels(["1", "8", "32", "128"])
    axes[1].legend(frameon=False, fontsize=8)
    for axis in axes:
        axis.grid(axis="y", alpha=0.25)
    fig.savefig(quality / "tradeoff.png", dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("quality", type=Path)
    parser.add_argument("resources", type=Path)
    args = parser.parse_args()
    plot(args.quality, args.resources)
