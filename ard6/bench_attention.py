"""Measure full-prefix and single-token cached CPU latency after fitting."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch as t

from .transformer_attention import Model, dataset


@t.inference_mode()
def benchmark(root):
    rows = []
    for seed in range(1601, 1606):
        trained = t.load(root / f"{seed}-models.pt", weights_only=True)
        x = dataset(seed)[-1][0]
        models = {}
        for name, unique, calls in (
            ("teacher", 4, 4),
            ("untied", 2, 2),
            ("shared", 1, 2),
        ):
            model = Model(unique, calls).eval()
            model.load_state_dict(trained[name])
            models[name] = model
        for batch in (1, 8, 32, 128):
            inputs = x[:batch]
            operations = {}
            for name, model in models.items():
                caches = [None] * model.calls
                for pos in range(inputs.shape[1] - 1):
                    _, caches = model.token(inputs[:, pos : pos + 1], pos, caches)
                ops = (
                    ("prefill", lambda model=model: model(inputs)),
                    (
                        "one_cached_token",
                        lambda model=model, caches=caches: model.token(
                            inputs[:, -1:], 5, caches
                        ),
                    ),
                )
                for operation, fn in ops:
                    key = (name, operation)
                    operations[key] = fn
                    for _ in range(10):
                        fn()
            keys = tuple(operations)
            samples = {key: [] for key in keys}
            for repeat in range(41):
                offset = (seed + repeat) % len(keys)
                for key in keys[offset:] + keys[:offset]:
                    fn = operations[key]
                    start = perf_counter_ns()
                    for _ in range(4):
                        fn()
                    samples[key].append((perf_counter_ns() - start) / 4000)
            for (model, operation), times in samples.items():
                rows.append(
                    dict(
                        seed=seed,
                        model=model,
                        operation=operation,
                        batch=batch,
                        median_us=float(np.median(times)),
                        samples=times,
                    )
                )
    (root / "timings.json").write_text(json.dumps(rows))
    for row in rows:
        ref = next(
            r
            for r in rows
            if (r["seed"], r["batch"], r["operation"], r["model"])
            == (row["seed"], row["batch"], row["operation"], "teacher")
        )
        row["speedup"] = ref["median_us"] / row["median_us"]
    with (root / "timing_summary.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "model",
                "operation",
                "batch",
                "mean_speedup",
                "median_speedup",
                "min",
                "max",
                "lo95",
                "hi95",
            ]
        )
        for model in ("untied", "shared"):
            for operation in ("prefill", "one_cached_token"):
                for batch in (1, 8, 32, 128):
                    v = np.array(
                        [
                            r["speedup"]
                            for r in rows
                            if (r["model"], r["operation"], r["batch"])
                            == (model, operation, batch)
                        ]
                    )
                    m = v.mean()
                    half = 2.776445 * v.std(ddof=1) / np.sqrt(5)
                    writer.writerow(
                        [
                            model,
                            operation,
                            batch,
                            m,
                            np.median(v),
                            min(v),
                            max(v),
                            m - half,
                            m + half,
                        ]
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    t.set_num_threads(1)
    t.set_num_interop_threads(1)
    benchmark(args.root)
