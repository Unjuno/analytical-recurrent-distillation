"""Measure the GPT-2 compressed inference graph on a fixed CPU workload."""

import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import tempfile
from time import perf_counter_ns

import numpy as np
import torch as t
from transformers import GPT2LMHeadModel

from .bench import Peak
from .gpt2_pilot import cache_size, paired_stage, six_stage


def shallow_cache(cache):
    result = copy.copy(cache)
    result.layers = [copy.copy(layer) for layer in cache.layers]
    return result


@t.inference_mode()
def benchmark(
    source,
    destination,
    shared_weights=None,
    length=16,
    repeats=7,
    shared8_weights=None,
    anchor8_weights=None,
    anchor6_weights=None,
    input_modulation_fit=None,
):
    if input_modulation_fit is not None and anchor6_weights is None:
        raise ValueError("input modulation requires anchored six-call weights")
    destination.mkdir(parents=True)
    teacher = GPT2LMHeadModel.from_pretrained(
        source, local_files_only=True, attn_implementation="eager"
    ).eval()
    models = {
        "teacher": teacher,
        "untied6": six_stage(teacher, False),
        "shared6": six_stage(teacher, True),
    }
    weights_digest = None
    if shared_weights is not None:
        with shared_weights.open("rb") as source_file:
            weights_digest = hashlib.file_digest(source_file, "sha256").hexdigest()
        del models["untied6"]
        models["shared6"].load_state_dict(t.load(shared_weights, weights_only=True))
    depth8_digest = None
    if shared8_weights is not None:
        with shared8_weights.open("rb") as stream:
            depth8_digest = hashlib.file_digest(stream, "sha256").hexdigest()
        models["shared8"] = paired_stage(teacher, True, 8)
        models["shared8"].load_state_dict(t.load(shared8_weights, weights_only=True))
    anchor8_digest = None
    if anchor8_weights is not None:
        with anchor8_weights.open("rb") as stream:
            anchor8_digest = hashlib.file_digest(stream, "sha256").hexdigest()
        models["anchor8"] = paired_stage(teacher, True, 8, anchored=True)
        models["anchor8"].load_state_dict(t.load(anchor8_weights, weights_only=True))
        if shared_weights is None:
            del models["untied6"], models["shared6"]
    anchor6_digest = None
    if anchor6_weights is not None:
        with anchor6_weights.open("rb") as stream:
            anchor6_digest = hashlib.file_digest(stream, "sha256").hexdigest()
        models["anchor6"] = paired_stage(teacher, True, 6, anchored=True)
        models["anchor6"].load_state_dict(t.load(anchor6_weights, weights_only=True))
        if "untied6" in models:
            del models["untied6"]
        if shared_weights is None:
            models.pop("shared6", None)
    modulation_metadata = {}
    if input_modulation_fit is not None:
        from .gpt2_step_bias import add_biases

        with input_modulation_fit.open("rb") as stream:
            raw = stream.read()
        fit = json.loads(raw)
        if fit["checkpoint"] != anchor6_digest:
            raise ValueError("fit and checkpoint hashes differ")
        model = copy.deepcopy(models["anchor6"])
        bias = add_biases(model, alternating=False, input_dependent=True)
        bias.copy_(t.tensor(fit["results"]["modulated"]["training"]["bias"]))
        models["modulated6"] = model
        modulation_metadata = dict(
            input_modulation_fit_sha256=hashlib.sha256(raw).hexdigest(),
            input_modulation_seed=fit["seed"],
        )
    payloads = {}
    for name, model in models.items():
        with tempfile.NamedTemporaryFile() as stream:
            t.save(model.state_dict(), stream)
            payloads[name] = os.fstat(stream.fileno()).st_size
    generator = t.Generator().manual_seed(1701)
    # Synthetic equal-length token IDs isolate inference graph costs.
    inputs = t.randint(teacher.config.vocab_size, (128, length), generator=generator)
    observations = []
    for batch in (1, 8, 32, 128):
        tokens = inputs[:batch]
        for operation in ("prefill", "cached_token"):
            setups = {}

            def prefill(model):
                return lambda: model(tokens, use_cache=True, logits_to_keep=1)

            def cached(model, base):
                return lambda: model(
                    tokens[:, -1:],
                    past_key_values=shallow_cache(base),
                    use_cache=True,
                    logits_to_keep=1,
                )

            for name, model in models.items():
                if operation == "prefill":
                    fn = prefill(model)
                    prior = None
                else:
                    prior = model(
                        tokens[:, :-1], use_cache=True, logits_to_keep=1
                    ).past_key_values
                    fn = cached(model, prior)
                for _ in range(2):
                    fn()
                setups[name] = (fn, prior)
            names = tuple(models)
            samples = {name: [] for name in names}
            for repeat in range(repeats):
                offset = repeat % len(names)
                for name in names[offset:] + names[:offset]:
                    fn, _ = setups[name]
                    start = perf_counter_ns()
                    fn()
                    samples[name].append((perf_counter_ns() - start) / 1000)
            for name, model in models.items():
                fn, prior = setups[name]
                tensors = tuple(model.parameters()) + tuple(model.buffers())
                buffers = (
                    []
                    if prior is None
                    else [(layer.keys, layer.values) for layer in prior.layers]
                )
                peak = Peak(tensors, (tokens, buffers))
                with peak:
                    out = fn()
                weights = sum(p.nbytes for p in tensors)
                pre_cache = 0 if prior is None else cache_size(prior)
                if prior is not None:
                    assert prior.get_seq_length() == length - 1
                depth = model.config.n_layer
                width = model.config.n_embd
                query_count = length if prior is None else 1
                macs = (
                    depth * query_count * (12 * width**2 + 2 * length * width)
                    + width * model.config.vocab_size
                )
                observations.append(
                    dict(
                        model=name,
                        batch=batch,
                        operation=operation,
                        median_us=float(np.median(samples[name])),
                        samples_us=samples[name],
                        parameter_and_buffer_bytes=weights,
                        serialized_bytes=payloads[name],
                        cache_bytes=cache_size(out.past_key_values),
                        macs_per_sequence=macs,
                        nominal_flops_per_sequence=2 * macs,
                        block_calls=depth,
                        **(
                            dict(
                                modulation_elements_per_sequence=4 * query_count * width
                            )
                            if name == "modulated6"
                            else {}
                        ),
                        peak_tensor_estimate=weights + pre_cache + peak.peak,
                    )
                )
    (destination / "trials.json").write_text(json.dumps(observations))
    cpu = Path("/proc/cpuinfo").read_text().split("\n\n")[0]
    (destination / "environment.json").write_text(
        json.dumps(
            dict(
                cpu=[x for x in cpu.splitlines() if "model name" in x or "MHz" in x],
                platform=platform.platform(),
                torch=t.__version__,
                threads=t.get_num_threads(),
                interop=t.get_num_interop_threads(),
                dtype="float32",
                backend=t.__config__.show(),
                warmup=2,
                repeats=repeats,
                length=length,
                checkpoint_revision=(source / "revision.txt").read_text().strip(),
                trained=any(
                    x is not None
                    for x in (
                        shared_weights,
                        shared8_weights,
                        anchor8_weights,
                        anchor6_weights,
                    )
                ),
                shared_checkpoint=shared_weights.name if shared_weights else None,
                shared_sha256=weights_digest,
                shared8_checkpoint=shared8_weights.name if shared8_weights else None,
                shared8_sha256=depth8_digest,
                anchor8_checkpoint=anchor8_weights.name if anchor8_weights else None,
                anchor8_sha256=anchor8_digest,
                anchor6_checkpoint=anchor6_weights.name if anchor6_weights else None,
                anchor6_sha256=anchor6_digest,
                **modulation_metadata,
            ),
            indent=2,
        )
    )
    with (destination / "summary.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "model",
                "batch",
                "operation",
                "median_us",
                "speedup",
                "sequences_per_second",
                "cache_bytes",
                "peak_tensor_estimate",
                "serialized_bytes",
                "macs_per_sequence",
                "nominal_flops_per_sequence",
                "block_calls",
            ]
        )
        for row in observations:
            teacher_row = next(
                r
                for r in observations
                if r["model"] == "teacher"
                and (r["batch"], r["operation"]) == (row["batch"], row["operation"])
            )
            writer.writerow(
                [
                    row["model"],
                    row["batch"],
                    row["operation"],
                    row["median_us"],
                    teacher_row["median_us"] / row["median_us"],
                    row["batch"] * 1e6 / row["median_us"],
                    row["cache_bytes"],
                    row["peak_tensor_estimate"],
                    row["serialized_bytes"],
                    row["macs_per_sequence"],
                    row["nominal_flops_per_sequence"],
                    row["block_calls"],
                ]
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--shared-weights", type=Path)
    parser.add_argument("--shared8-weights", type=Path)
    parser.add_argument("--anchor8-weights", type=Path)
    parser.add_argument("--anchor6-weights", type=Path)
    parser.add_argument("--input-modulation-fit", type=Path)
    parser.add_argument("--length", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.length < 2 or args.repeats < 1:
        parser.error("length must be at least 2 and repeats positive")
    t.set_num_threads(1)
    t.set_num_interop_threads(1)
    benchmark(
        args.source,
        args.output,
        args.shared_weights,
        args.length,
        args.repeats,
        args.shared8_weights,
        args.anchor8_weights,
        args.anchor6_weights,
        args.input_modulation_fit,
    )
