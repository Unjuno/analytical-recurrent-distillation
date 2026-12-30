"""Post hoc Digits error localization, never used for fitting or selection."""

from pathlib import Path
import numpy as np
import sys, csv


def analyze(root):
    with (root / "margins.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            "seed method disagreements low_margin_disagreements teacher_correct_lost teacher_errors_fixed".split()
        )
        for seed in range(201, 206):
            with np.load(root / f"digits-{seed}.npz") as raw:
                z = raw["teacher"]
                scores = np.sort(z, axis=1)
                low = np.argsort(scores[:, -1] - scores[:, -2])[: len(z) // 5]
                teacher = z.argmax(1)
                ok = teacher == raw["y"]
                for m in ("shallow", "labels", "distill", "mix"):
                    pred = raw[m].argmax(1)
                    diff = pred != teacher
                    w.writerow(
                        [
                            seed,
                            m,
                            diff.sum(),
                            diff[low].sum(),
                            (ok & diff).sum(),
                            (~ok & (pred == raw["y"])).sum(),
                        ]
                    )


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))
