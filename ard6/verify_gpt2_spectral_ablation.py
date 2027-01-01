"""Validate spectral interventions and render decision and energy retention."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def summarize(path):
    payload = json.loads(path.read_text())
    records = payload["rows"]
    assert len(records) == 60
    assert len({(r["training_rank"], r["kept"], r["seed"]) for r in records}) == 60
    assert len({r["weight_parameters"] for r in records}) == 1
    for row in records:
        if row["kept"] == "full":
            assert row["checkpoint_agreement"] == 1.0
    for sample in payload["generation"]:
        assert sample["prefix"] == next(
            (
                i
                for i, (a, b) in enumerate(
                    zip(sample["tokens"], sample["teacher_tokens"])
                )
                if a != b
            ),
            6,
        )
    summary = []
    ranks = (0, 1, 2, 8, 32, "full")
    for train_rank in (16, 64):
        for kept in ranks:
            rows = [
                r
                for r in records
                if (r["training_rank"], r["kept"]) == (train_rank, kept)
            ]
            spectra = [
                v["energy"]
                for v in payload["spectra"]
                if (v["training_rank"], v["kept"]) == (train_rank, kept)
            ]
            gen = [
                g
                for g in payload["generation"]
                if (g["training_rank"], g["kept"]) == (train_rank, kept)
            ]
            assert len(spectra) == 8
            result = dict(
                training_rank=train_rank,
                kept=kept,
                mean_energy=np.mean(spectra),
                min_energy=min(spectra),
            )
            full = {
                r["seed"]: r
                for r in records
                if r["training_rank"] == train_rank and r["kept"] == "full"
            }
            for metric in ("agreement", "checkpoint_agreement", "nll", "kl"):
                values = np.array([r[metric] for r in rows])
                result[metric] = values.mean()
                result[metric + "_min"] = min(values)
                result[metric + "_max"] = max(values)
                if metric != "checkpoint_agreement":
                    delta = values - np.array([full[r["seed"]][metric] for r in rows])
                    mean = delta.mean()
                    half = 2.776445 * delta.std(ddof=1) / np.sqrt(len(delta))
                    result[f"{metric}_delta"] = mean
                    result[f"{metric}_delta_lo95"] = mean - half
                    result[f"{metric}_delta_hi95"] = mean + half
            result["mean_greedy_prefix"] = (
                np.mean([g["prefix"] for g in gen]) if gen else ""
            )
            summary.append(result)
    with path.with_name("summary.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    for rank in (16, 64):
        rows = [r for r in summary if r["training_rank"] == rank]
        axes[0].plot(
            range(6),
            [100 * r["agreement"] for r in rows],
            "o-",
            label=f"Train rank {rank}",
        )
        axes[1].plot(
            range(6),
            [100 * r["checkpoint_agreement"] for r in rows],
            "o-",
            label=f"Train rank {rank}",
        )
    axes[0].set(
        xticks=range(6),
        xticklabels=ranks,
        xlabel="SVD directions kept per matrix",
        ylabel="Teacher Top-1 agreement (%)",
    )
    axes[1].set(
        xticks=range(6),
        xticklabels=ranks,
        xlabel="SVD directions kept per matrix",
        ylabel="Agreement with full checkpoint (%)",
    )
    for axis in axes:
        axis.legend(frameon=False)
        axis.grid(alpha=0.25)
    fig.savefig(path.with_name("spectral-ablation.png"), dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    summarize(parser.parse_args().input)
