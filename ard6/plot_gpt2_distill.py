"""Plot paired test metrics before and after local distillation."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def plot(root):
    with (root / "metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    cells = {(row["seed"], row["model"], row["phase"]): row for row in rows}
    seeds = sorted({row["seed"] for row in rows})
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), layout="constrained")
    for axis, metric, title, scale in zip(
        axes,
        ("agreement", "nll", "kl"),
        (
            "Teacher Top-1 agreement (%)",
            "Next-token NLL (nats)",
            "Teacher-to-student KL (nats)",
        ),
        (100, 1, 1),
    ):
        for model, color, shift in (
            ("untied", "#2455a4", -0.06),
            ("shared", "#a23a35", 0.06),
        ):
            for index, seed in enumerate(seeds):
                values = [
                    float(cells[seed, model, phase][metric]) * scale
                    for phase in ("baseline", "trained")
                ]
                axis.plot(
                    [shift, 1 + shift],
                    values,
                    "o-",
                    color=color,
                    alpha=0.65,
                    label=model.capitalize() if index == 0 else None,
                )
        axis.set_xticks([0, 1], ["Initial", "Distilled"])
        axis.set_title(title, fontsize=10)
        axis.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False)
    fig.savefig(root / "paired.png", dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    plot(parser.parse_args().root)
