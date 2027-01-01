"""Verify stage-local replication and summarize continuation deltas."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def summarize(root, prior):
    rows = []
    for seed in range(1701, 1706):
        result = json.loads((root / f"{seed}.json").read_text())
        original = json.loads((prior / f"{seed}.json").read_text())
        assert result["seed"] == original["seed"] == seed
        for name, record in result["results"].items():
            previous = original["scores"][name]["trained"]
            for metric in ("agreement", "nll", "kl"):
                np.testing.assert_allclose(
                    record["local"][metric], previous[metric], rtol=1e-5, atol=1e-6
                )
            np.testing.assert_array_equal(
                record["local"]["token_top1"], previous["token_top1"]
            )
            validation = record["training"]["validation"]
            assert (
                record["training"]["selected_step"]
                == min(validation, key=lambda row: row["kl_temperature_2"])["step"]
            )
            for sample in record["generation"]:
                assert sample["prefix"] == next(
                    (
                        i
                        for i, (a, b) in enumerate(
                            zip(sample["tokens"], sample["teacher_tokens"])
                        )
                        if a != b
                    ),
                    8,
                )
            for metric in ("agreement", "nll", "kl"):
                local, tuned = record["local"][metric], record["end_to_end"][metric]
                rows.append(
                    dict(
                        seed=seed,
                        model=name,
                        metric=metric,
                        local=local,
                        end_to_end=tuned,
                        delta=tuned - local,
                    )
                )
    with (root / "metrics.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (root / "summary.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "model",
                "metric",
                "measurement",
                "mean",
                "median",
                "min",
                "max",
                "lo95",
                "hi95",
            ]
        )
        for name in ("untied", "shared"):
            for metric in ("agreement", "nll", "kl"):
                group = [r for r in rows if (r["model"], r["metric"]) == (name, metric)]
                for key in ("local", "end_to_end", "delta"):
                    values = np.array([r[key] for r in group])
                    mean = values.mean()
                    half = 2.776445 * values.std(ddof=1) / np.sqrt(5)
                    writer.writerow(
                        [
                            name,
                            metric,
                            key,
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
    parser.add_argument("prior", type=Path)
    args = parser.parse_args()
    summarize(args.root, args.prior)
