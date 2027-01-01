"""Validate GPT-2 pilot records and summarize prompt-level outcomes."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def summarize(path):
    payload = json.loads(path.read_text())
    rows = payload["rows"]
    by_key = {(r["group"], r["index"], r["model"]): r for r in rows}
    assert len(rows) == len(by_key) == 60
    for (group, index, _), row in by_key.items():
        teacher = by_key[group, index, "teacher"]
        assert len(teacher["tokens"]) == len(row["tokens"]) == 12
        prefix = next(
            (
                i
                for i, (a, b) in enumerate(zip(row["tokens"], teacher["tokens"]))
                if a != b
            ),
            12,
        )
        assert row["greedy_prefix"] == prefix
        assert 0 <= row["cache_agreement"] <= 12
        assert row["cache_bytes"] > 0
    with path.with_name("summary.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["model", "metric", "mean", "median", "min", "max"])
        for model in ("teacher", "untied6", "shared6"):
            group = [r for r in rows if r["model"] == model]
            for metric in (
                "agreement",
                "kl",
                "greedy_prefix",
                "cache_max_error",
                "cache_agreement",
                "cache_bytes",
                "unique_parameters",
            ):
                values = np.array([r[metric] for r in group])
                writer.writerow(
                    [
                        model,
                        metric,
                        values.mean(),
                        np.median(values),
                        values.min(),
                        values.max(),
                    ]
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    summarize(parser.parse_args().input)
