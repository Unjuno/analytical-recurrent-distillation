"""Test smaller output-loss updates and an independent validation KL guard."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch as t
from torch.nn import functional as F

from .gpt2_generation_gate import generate, prefixes
from .gpt2_output_readout import fit_trajectory, select_checkpoint
from .gpt2_pilot import PROMPTS
from .gpt2_residual_readout import attach
from .gpt2_state_probes import collect, compare, probe


def run(source, corpus, weights, output, seed, ranking=False):
    tok, teacher, model, data, hashes, states, targets = collect(
        source, corpus, weights, seed
    )
    train, val, test = (state["final"].clone() for state in states)
    targets = [x.clone() for x in targets]
    head = model.lm_head.weight.detach().clone()
    with t.no_grad():
        w, b, ridge = probe(train, targets[0] - train, val, targets[1] - val)
    options = {"ridge": (w, b, None, "initial")}
    traces, seconds = {}, {}
    methods = (
        (("soft", "output", 0.00003), ("ranked", "ranked", 0.00003))
        if ranking
        else (("standard", "output", 0.0003), ("small", "output", 0.00003))
    )
    for name, objective, lr in methods:
        start = perf_counter()
        candidates, trace = fit_trajectory(
            train, targets[0], val, targets[1], head, (w, b), objective, seed, lr
        )
        seconds[name] = perf_counter() - start
        traces[name] = trace
        guards = (True,) if ranking else (False, True) if name == "small" else (False,)
        for guard in guards:
            fw, fb, meta = select_checkpoint(candidates, trace, require_kl=guard)
            step = meta["selected"]
            options["guarded" if guard and not ranking else name] = (
                fw,
                fb,
                step,
                "initial" if step == 0 else f"{name}-{step}",
            )

    with t.inference_mode():
        target = data[2][:, 1:].flatten()
        reference = F.linear(targets[2], head)
        groups = dict(
            wiki=[data[2][:, :8]],
            hand=[tok(group[0], return_tensors="pt").input_ids for group in PROMPTS],
        )
        expected = {
            key: [generate(teacher, p)["tokens"] for p in prompts]
            for key, prompts in groups.items()
        }
        evaluated, results = {}, {}
        for name, (fw, fb, step, key) in options.items():
            if key not in evaluated:
                hidden = test + (test @ fw + fb)
                row = compare(
                    F.linear(hidden, head), reference, target, hidden, targets[2]
                )
                with attach(model, "final", fw, fb, 1.0):
                    observed = model(data[2][:2, :-1], use_cache=False).logits.flatten(
                        0, 1
                    )
                    t.testing.assert_close(
                        observed, F.linear(hidden[:32], head), atol=4e-4, rtol=5e-5
                    )
                    groups_out = {}
                    for label, prompts in groups.items():
                        samples = []
                        for prompt, teacher_tokens in zip(
                            prompts, expected[label], strict=True
                        ):
                            case = generate(model, prompt, audit=True)
                            case["prefixes"] = prefixes(case["tokens"], teacher_tokens)
                            samples.append(case)
                        groups_out[label] = samples
                    row["generation"] = groups_out
                evaluated[key] = row
            results[name] = dict(evaluated[key], selected=step)
    with weights.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    record = dict(
        seed=seed,
        checkpoint=digest,
        windows=hashes,
        ridge=ridge,
        validation=traces,
        training_seconds=seconds,
        teacher=reference.argmax(-1).tolist(),
        actual=target.tolist(),
        expected=expected,
        results=results,
    )
    (output / f"{seed}.json").write_text(
        json.dumps(record, separators=(",", ":")) + chr(10)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("source", "corpus", "weights", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("--ranking", action="store_true")
    args = parser.parse_args()
    t.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / f"{args.seed}.json").exists():
        parser.error("seed already recorded")
    run(args.source, args.corpus, args.weights, args.output, args.seed, args.ranking)
