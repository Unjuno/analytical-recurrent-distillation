"""Summarize observed gates and paired agreement differences for segment sampling experiments."""

import csv
import json
from pathlib import Path
import sys

import numpy as np


def summarize(root):
    local = (root / "digits-601.json").exists()
    hybrid = (root / "digits-701.json").exists()
    seeds = range(701, 706) if hybrid else range(601, 606) if local else range(501, 506)
    methods = (
        ("random_segment", "pixel_noise", "translation")
        if local
        else ("random_segment", "bisected_segment", "mixed_segment")
    )
    if hybrid:
        methods = ("translation", "translation_label25", "translation_label50")
    trajectory = (root / "digits-801.json").exists()
    anneal = (root / "digits-901.json").exists()
    if trajectory:
        seeds = range(801, 806)
        methods = ("translation", "translation_final", "translation_path")
    if anneal:
        seeds = range(901, 906)
        methods = ("translation", "translation_path", "translation_anneal")
    fitted = (root / "digits-1001.json").exists()
    if fitted:
        seeds = range(1001, 1006)
        methods = ("translation", "translation_mean_init", "translation_ridge_init")
    freeze = (root / "digits-1101.json").exists()
    if freeze:
        seeds = range(1101, 1106)
        methods = (
            "translation",
            "translation_mean_init",
            "translation_frozen",
            "translation_mean_init_frozen",
        )
    step_bias = (root / "digits-1201.json").exists()
    if step_bias:
        seeds = range(1201, 1206)
        methods = (
            "translation",
            "translation_mean_init",
            "translation_step",
            "translation_mean_init_step",
        )
    ranking = (root / "digits-1301.json").exists()
    if ranking:
        seeds = range(1301, 1306)
        methods = (
            "translation_mean_init_step",
            "translation_match_step",
            "translation_hinge_step",
        )
    calibration = (root / "digits-1401.json").exists()
    if calibration:
        seeds = range(1401, 1406)
        methods = ("translation_mean_init_step", "calibrate_logits", "calibrate_hidden")
    table = []
    for seed in seeds:
        rows = json.loads((root / f"digits-{seed}.json").read_text())["rows"]
        indexed = {(row["method"], row["batch"]): row for row in rows}
        assert len(rows) == len(indexed) == 4 * (1 + len(methods))
        teacher = indexed["teacher", 1]
        with np.load(root / f"digits-{seed}.npz") as raw:
            target = raw["teacher"].argmax(1)
            for method in methods:
                agreement = (raw[method].argmax(1) == target).mean()
                fidelity = indexed[method, 1]
                np.testing.assert_allclose(agreement, fidelity["agree"], atol=1e-7)
                all_batches = all(
                    row["us"] < ref["us"]
                    and row["peak"] < ref["peak"]
                    and row["file_bytes"] < ref["file_bytes"]
                    and row["depth"] * 2 <= ref["depth"]
                    for b in (1, 8, 32, 128)
                    for row, ref in [(indexed[method, b], indexed["teacher", b])]
                )
                drop = 100 * (teacher["acc"] - fidelity["acc"])
                passed = (
                    all_batches
                    and teacher["acc"] >= 0.95 - 1e-7
                    and agreement >= 0.99
                    and drop <= 0.5
                )
                table.append((seed, method, 100 * agreement, drop, int(passed)))
    with (root / "gates.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            ("seed", "method", "agreement_pct", "accuracy_drop_pp", "all_batches_pass")
        )
        writer.writerows(table)
    agreement = {(seed, method): rate for seed, method, rate, _, _ in table}
    comparisons = (
        [(m, methods[0]) for m in methods[1:]]
        if local
        or hybrid
        or trajectory
        or anneal
        or fitted
        or freeze
        or step_bias
        or ranking
        or calibration
        else [(methods[-1], b) for b in methods[:2]]
    )
    if freeze or step_bias:
        comparisons.extend([(methods[3], methods[1]), (methods[3], methods[2])])
    for method, baseline in comparisons:
        delta = np.array([agreement[s, method] - agreement[s, baseline] for s in seeds])
        half = 2.776445 * delta.std(ddof=1) / np.sqrt(5)
        print(method, baseline, delta.mean(), delta.mean() - half, delta.mean() + half)


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
