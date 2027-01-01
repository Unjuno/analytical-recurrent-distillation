"""Summarize the two-block restoration diagnostic and paired interactions."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def verify(source):
    payload = json.loads(source.read_text())
    rows = {(r["seed"], r["model"]): r for r in payload["rows"]}
    assert len(rows) == 20
    modes = ("student", "restore_early", "restore_late", "teacher")
    ids = range(2801, 2806)
    for seed in ids:
        assert len({rows[seed, m]["test_hash"] for m in modes}) == 1
        assert [rows[seed, m]["calls"] for m in modes] == [6, 9, 9, 12]
        assert rows[seed, "teacher"]["agreement"] == 1
    records = []
    for seed in ids:
        out = {"seed": seed}
        for metric in ("agreement", "nll", "kl"):
            s, e, l, t = [rows[seed, m][metric] for m in modes]
            for name, value in zip(modes, (s, e, l, t)):
                out[f"{name}_{metric}"] = value
            out[f"early_gain_{metric}"] = e - s
            out[f"late_gain_{metric}"] = l - s
            out[f"early_minus_late_{metric}"] = e - l
            out[f"interaction_{metric}"] = t - e - l + s
        records.append(out)
    with source.with_name("paired.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    with source.with_name("summary.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["metric", "mean", "median", "min", "max", "lo95", "hi95"])
        for key in list(records[0])[1:]:
            values = np.array([r[key] for r in records])
            mean = values.mean()
            half = 2.776445 * values.std(ddof=1) / np.sqrt(5)
            writer.writerow(
                [
                    key,
                    mean,
                    np.median(values),
                    min(values),
                    max(values),
                    mean - half,
                    mean + half,
                ]
            )
    for row in payload["generation"]:
        assert row["prefix"] == next(
            (
                i
                for i, (a, b) in enumerate(zip(row["tokens"], row["teacher_tokens"]))
                if a != b
            ),
            8,
        )
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.3), layout="constrained")
    for seed in ids:
        axes[0].plot(
            range(4),
            [100 * rows[seed, m]["agreement"] for m in modes],
            "o-",
            alpha=0.65,
        )
    axes[0].set(
        xticks=range(4),
        xticklabels=["Neither", "Early", "Late", "Both"],
        xlabel="Restored blocks",
        ylabel="Teacher Top-1 (%)",
    )
    for name in modes[:3]:
        mean = np.mean([rows[seed, name]["relative_state_mse"] for seed in ids], axis=0)
        axes[1].plot(range(4), mean, "o-", label=name.replace("_", " ").capitalize())
    axes[1].set(
        xticks=range(4),
        xticklabels=["Input", "Early", "Late", "Output"],
        ylabel="Relative hidden-state MSE",
    )
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
    fig.savefig(source.with_name("splice.png"), dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    verify(parser.parse_args().input)
