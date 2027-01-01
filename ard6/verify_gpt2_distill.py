"""Check GPT-2 distillation records and summarize paired sequence-level metrics."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def summarize(root):
    rows = []
    for seed in range(1701, 1706):
        payload = json.loads((root / f"{seed}.json").read_text())
        assert payload["seed"] == seed
        scores = payload["scores"]
        teacher = np.array(scores["teacher"]["token_top1"])
        assert teacher.shape == (24, 16)
        for name in ("untied", "shared"):
            record = scores[name]
            for phase in ("baseline", "trained"):
                stats = record[phase]
                agree = (teacher == np.array(stats["token_top1"])).mean()
                np.testing.assert_allclose(stats["agreement"], agree, atol=1e-7)
                rows.append(
                    dict(
                        seed=seed,
                        model=name,
                        phase=phase,
                        agreement=agree,
                        nll=stats["nll"],
                        kl=stats["kl"],
                        parameters=stats["weight_parameters"],
                    )
                )
            for pair in record["layer_fits"]:
                assert (
                    pair["selected_step"]
                    == min(pair["validation"], key=lambda p: p[1])[0]
                )
            for row in record["generation"]:
                assert len(row["tokens"]) == len(row["teacher_tokens"]) == 8
                assert row["prefix"] == next(
                    (
                        j
                        for j, (a, b) in enumerate(
                            zip(row["tokens"], row["teacher_tokens"])
                        )
                        if a != b
                    ),
                    8,
                )
        assert (
            scores["untied"]["baseline"]["token_top1"]
            == scores["shared"]["baseline"]["token_top1"]
        )
    with (root / "metrics.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (root / "summary.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["comparison", "metric", "mean", "median", "min", "max", "lo95", "hi95"]
        )
        indexed = {(r["seed"], r["model"], r["phase"]): r for r in rows}
        comparisons = (
            ("untied", ("untied", "trained"), None),
            ("shared", ("shared", "trained"), None),
            ("untied_gain", ("untied", "trained"), ("untied", "baseline")),
            ("shared_gain", ("shared", "trained"), ("shared", "baseline")),
            ("shared_minus_untied", ("shared", "trained"), ("untied", "trained")),
        )
        for name, left, right in comparisons:
            for metric in ("agreement", "nll", "kl"):
                values = np.array(
                    [
                        indexed[s, *left][metric]
                        - (indexed[s, *right][metric] if right else 0)
                        for s in range(1701, 1706)
                    ]
                )
                mean = values.mean()
                half = 2.776445 * values.std(ddof=1) / np.sqrt(5)
                writer.writerow(
                    [
                        name,
                        metric,
                        mean,
                        np.median(values),
                        min(values),
                        max(values),
                        mean - half,
                        mean + half,
                    ]
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    summarize(parser.parse_args().root)
