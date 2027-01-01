"""Recompute pilot scores and derive paired seed-level statistics."""

import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch as t


def summarize(root):
    records = []
    for seed in range(1501, 1506):
        scores = json.loads((root / f"{seed}.json").read_text())
        logits = t.load(root / f"{seed}-logits.pt", weights_only=True)
        target = logits["teacher"].argmax(1)
        for name, score in scores.items():
            top = logits[name].argmax(1)
            np.testing.assert_allclose(
                score["accuracy"], (top == logits["y"]).float().mean().item()
            )
            np.testing.assert_allclose(
                score["agreement"], (top == target).float().mean().item()
            )
            kl = t.nn.functional.kl_div(
                logits[name].log_softmax(1),
                logits["teacher"].softmax(1),
                reduction="batchmean",
            )
            np.testing.assert_allclose(score["kl"], kl.item(), atol=1e-6)
            records.append(
                (
                    seed,
                    name,
                    score["accuracy"],
                    score["agreement"],
                    score["kl"],
                    score["parameters"],
                )
            )
    with (root / "metrics.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["seed", "model", "accuracy", "agreement", "kl", "parameters"])
        writer.writerows(records)
    for name in ("teacher", "untied", "shared"):
        values = np.array([r[2:] for r in records if r[1] == name])
        print(name, values.mean(axis=0), values.min(axis=0), values.max(axis=0))


if __name__ == "__main__":
    t.set_num_threads(1)
    summarize(Path(sys.argv[1]))
