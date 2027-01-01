"""Audit the margin of segment samples using training data and fitted teachers."""

import csv
from pathlib import Path
import sys

import torch

from .data import split
from .deep import forward


@torch.inference_mode()
def audit(checkpoints, output):
    with output.open("x") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            ["seed", "method", "mean_margin", "median_margin", "fraction_below_one"]
        )
        for seed in range(401, 406):
            x, _, _, (train, _, _) = split("digits", seed)
            x = x[train]
            models, *_ = torch.load(
                checkpoints / f"digits-{seed}.pt", weights_only=True
            )
            teacher = models["teacher"]
            origin = forward(teacher, x).argmax(1)
            distance = torch.cdist(x, x).masked_fill(
                origin[:, None] == origin[None, :], float("inf")
            )
            partner = x[distance.argmin(1)]
            for method in ("random_segment", "bisected_segment"):
                generator = torch.Generator().manual_seed(seed + 2000)
                low, high = x, partner
                for _ in range(5):
                    fraction = (
                        0.5
                        if method == "bisected_segment"
                        else torch.rand((len(x), 1), generator=generator)
                    )
                    logits = forward(teacher, low.lerp(high, fraction))
                    if method == "bisected_segment":
                        mid = low.lerp(high, fraction)
                        same = (logits.argmax(1) == origin)[:, None]
                        low = torch.where(same, mid, low)
                        high = torch.where(same, high, mid)
                        assert torch.equal(forward(teacher, low).argmax(1), origin)
                        assert (forward(teacher, high).argmax(1) != origin).all()
                top = logits.topk(2).values
                margin = top[:, 0] - top[:, 1]
                writer.writerow(
                    [
                        seed,
                        method,
                        margin.mean().item(),
                        margin.median().item(),
                        (margin < 1).float().mean().item(),
                    ]
                )


if __name__ == "__main__":
    audit(*map(Path, sys.argv[1:]))
