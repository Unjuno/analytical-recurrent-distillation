"""Audit teacher runner-up and label outcomes among held-out disagreements."""

import csv
from pathlib import Path
import sys

import numpy as np


def summarize(root):
    with (root / "ranking_errors.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            (
                "seed",
                "method",
                "disagree",
                "student_chose_runner_up",
                "teacher_correct_lost",
                "teacher_errors_fixed",
            )
        )
        for seed in range(1301, 1306):
            with np.load(root / f"digits-{seed}.npz") as raw:
                teacher = raw["teacher"]
                top = teacher.argmax(axis=1)
                masked = teacher.copy()
                masked[np.arange(len(top)), top] = -np.inf
                second = masked.argmax(axis=1)
                true = raw["y"]
                for method in (
                    "translation_mean_init_step",
                    "translation_match_step",
                    "translation_hinge_step",
                ):
                    student = raw[method].argmax(axis=1)
                    disagree = student != top
                    writer.writerow(
                        [
                            seed,
                            method,
                            disagree.sum(),
                            (student == second).sum(),
                            ((top == true) & disagree).sum(),
                            ((top != true) & (student == true)).sum(),
                        ]
                    )


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
