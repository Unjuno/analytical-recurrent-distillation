"""Paired CPU benchmarks for the complete contextual retrieval models."""

import argparse
import csv
import io
import json
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np
import torch as t

from .bench import Peak
from .transformer_ffn import Context, Network, block, dataset


def restore(directory, seed):
    checkpoints = t.load(directory / f"{seed}.pt", weights_only=True)
    models = {}
    for name, unique, calls in (("teacher", 8, 8), ("untied", 3, 3), ("shared", 1, 3)):
        model = Network(Context(), [block() for _ in range(unique)], calls).eval()
        model.load_state_dict(checkpoints[name])
        models[name] = model
    return models


@t.inference_mode()
def benchmark(checkpoints, evidence, output):
    output.mkdir(parents=True)
    cpu = Path("/proc/cpuinfo").read_text().split("\n\n")[0]
    env = dict(
        cpu=[
            line for line in cpu.splitlines() if "model name" in line or "MHz" in line
        ],
        platform=platform.platform(),
        torch=t.__version__,
        dtype="float32",
        threads=t.get_num_threads(),
        interop=t.get_num_interop_threads(),
        backend=t.__config__.show(),
        warmup=10,
        repeats=61,
        inner=8,
    )
    (output / "environment.json").write_text(json.dumps(env, indent=2))
    rows = []
    for seed in range(1501, 1506):
        models = restore(checkpoints, seed)
        x, y = dataset(seed)[-1]
        raw = t.load(evidence / f"{seed}-logits.pt", weights_only=True)
        t.testing.assert_close(y, raw["y"], atol=0, rtol=0)
        for name, model in models.items():
            t.testing.assert_close(model(x), raw[name], atol=1e-6, rtol=1e-5)
        samples = {}
        for batch in (1, 8, 32, 128):
            inputs = x[:batch].contiguous()
            names = tuple(models)
            for model in models.values():
                for _ in range(10):
                    model(inputs)
            times = {name: [] for name in names}
            for repeat in range(61):
                offset = (seed + repeat) % len(names)
                for name in names[offset:] + names[:offset]:
                    model = models[name]
                    start = perf_counter_ns()
                    for _ in range(8):
                        model(inputs)
                    times[name].append((perf_counter_ns() - start) / 8000)
            samples[str(batch)] = times
            for name, model in models.items():
                state = model.state_dict()
                meter = Peak(state, inputs)
                # Use the same eager attention dispatch as the timed path.
                with meter:
                    model(inputs)
                payload = io.BytesIO()
                t.save(state, payload)
                weights = sum(p.nbytes for p in state.values())
                median = float(np.median(times[name]))
                calls = model.calls
                # QKV/output, attention scores and values, FFN projections, readout.
                macs = 4 * 6 * 32**2 + 2 * 6**2 * 32 + calls * 2 * 32 * 64 + 32 * 8
                rows.append(
                    dict(
                        seed=seed,
                        model=name,
                        batch=batch,
                        median_us=median,
                        throughput=batch * 1e6 / median,
                        tensor_peak_bytes=weights + meter.peak,
                        workspace_tensor_bytes=meter.peak,
                        weight_bytes=weights,
                        file_bytes=payload.tell(),
                        ffns=calls,
                        affine_depth=2 * calls + 3,
                        product_depth=2 * calls + 5,
                        macs_per_example=macs,
                        flops_estimate=2 * macs,
                    )
                )
        (output / f"timing-{seed}.json").write_text(json.dumps(samples))
    for row in rows:
        teacher = next(
            r
            for r in rows
            if (r["seed"], r["batch"], r["model"])
            == (row["seed"], row["batch"], "teacher")
        )
        row["speedup"] = teacher["median_us"] / row["median_us"]
        row["peak_ratio"] = row["tensor_peak_bytes"] / teacher["tensor_peak_bytes"]
    with (output / "measurements.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (output / "summary.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            ["model", "batch", "metric", "mean", "median", "min", "max", "lo95", "hi95"]
        )
        for name in ("teacher", "untied", "shared"):
            for batch in (1, 8, 32, 128):
                group = [r for r in rows if (r["model"], r["batch"]) == (name, batch)]
                for metric in list(rows[0])[3:]:
                    v = np.array([r[metric] for r in group])
                    mean = v.mean()
                    half = 2.776445 * v.std(ddof=1) / np.sqrt(5)
                    writer.writerow(
                        [
                            name,
                            batch,
                            metric,
                            mean,
                            np.median(v),
                            min(v),
                            max(v),
                            mean - half,
                            mean + half,
                        ]
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("checkpoints", "evidence", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    t.set_num_threads(1)
    t.set_num_interop_threads(1)
    benchmark(args.checkpoints, args.evidence, args.output)
