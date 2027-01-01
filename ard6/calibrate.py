"""Fit and fuse train-only teacher logit corrections into a recurrent readout."""

from pathlib import Path
import sys
from time import perf_counter

import torch as t
from torch.nn import functional as F

from .data import split
from .deep import forward, train


def fit(student, source, reference, validation, val_ref, val_labels, name):
    logits, hidden, _ = forward(student, source, trace=True)
    readout, bias = student["layers"][-1]
    features = logits if name == "calibrate_logits" else hidden
    design = F.pad(features.double(), (0, 1), value=1)
    val_top = val_ref.argmax(1)
    best = None
    candidates = []
    for penalty in (0.01, 0.1, 1.0):
        regularizer = t.eye(design.shape[1], dtype=design.dtype) * penalty
        coefficients = t.linalg.solve(
            design.T @ design / len(design) + regularizer,
            design.T @ (reference - logits).double() / len(design),
        ).float()
        correction, offset = coefficients[:-1].T, coefficients[-1]
        if name == "calibrate_logits":
            offset = offset + correction @ bias
            correction = correction @ readout
        for strength in (0.0, 0.25, 0.5, 1.0):
            layers = [
                *student["layers"][:-1],
                (readout + strength * correction, bias + strength * offset),
            ]
            model = dict(student, mode=name, layers=layers)
            pred = forward(model, validation).argmax(1)
            score = (
                int((pred == val_top).sum()),
                int((pred == val_labels).sum()),
                -strength,
            )
            candidates.append((penalty, strength, *score[:2]))
            if best is None or score > best[0]:
                best = (score, model, penalty, strength)
    return best[1], {"selected": best[2:], "trials": candidates}


@t.no_grad()
def calibrate(models, times, history, seed):
    x, y, _, (tr, va, _) = split("digits", seed)
    teacher = models["teacher"]
    student = models["translation_mean_init_step"]
    start = perf_counter()
    train_ref, val_ref = forward(teacher, x[tr]), forward(teacher, x[va])
    setup = perf_counter() - start
    for name in ("calibrate_logits", "calibrate_hidden"):
        start = perf_counter()
        models[name], history[name] = fit(
            student, x[tr], train_ref, x[va], val_ref, y[va], name
        )
        times[name] = perf_counter() - start + setup


if __name__ == "__main__":
    root = Path(sys.argv[1])
    root.mkdir(parents=True, exist_ok=True)
    for seed in range(1401, 1406):
        path = root / f"digits-{seed}.pt"
        with path.open("xb") as stream:
            print(seed, flush=True)
            models, times, x, y, history = train(
                "digits", seed, bisect=True, calibration=True
            )
            calibrate(models, times, history, seed)
            t.save((models, times, x, y, history), stream)
