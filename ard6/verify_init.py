"""Reconstruct each initial student and measure its validation fidelity."""

import csv
from pathlib import Path
import sys

import torch as t
from torch import nn

from .data import split
from .deep import forward, initialize_recurrent


@t.no_grad()
def audit(checkpoints, output):
    with output.open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["seed", "method", "agreement", "accuracy", "hidden_mse"])
        for seed in range(1001, 1006):
            x, y, classes, (train, val, _) = split("digits", seed)
            models, *_ = t.load(checkpoints / f"digits-{seed}.pt", weights_only=True)
            teacher = models["teacher"]
            teacher_logits, target, _ = forward(teacher, x[val], trace=True)
            for mode in (
                "translation",
                "translation_mean_init",
                "translation_ridge_init",
            ):
                t.manual_seed(seed)
                encoder = nn.Linear(x.shape[1], 128)
                block = nn.Linear(128, 128)
                readout = nn.Linear(128, classes)
                for layer, (weight, bias) in zip(
                    (encoder, readout), (teacher["layers"][0], teacher["layers"][-1])
                ):
                    layer.weight.copy_(weight)
                    layer.bias.copy_(bias)
                if mode.endswith("_init"):
                    initialize_recurrent(block, teacher, x[train], mode)
                student = {
                    "calls": 3,
                    "layers": [
                        (layer.weight, layer.bias)
                        for layer in (encoder, block, readout)
                    ],
                }
                logits, hidden, _ = forward(student, x[val], trace=True)
                top = logits.argmax(1)
                writer.writerow(
                    [
                        seed,
                        mode,
                        (top == teacher_logits.argmax(1)).float().mean().item(),
                        (top == y[val]).float().mean().item(),
                        (hidden - target).square().mean().item(),
                    ]
                )


if __name__ == "__main__":
    audit(*map(Path, sys.argv[1:]))
