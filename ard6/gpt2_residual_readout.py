"""Fit skip-connected middle and final residual readouts on frozen GPT-2."""

import argparse
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

import torch as t
from torch.nn import functional as F

from .gpt2_pilot import PROMPTS, decode
from .gpt2_state_probes import collect, compare, probe


SCALES = (0.0, 0.125, 0.25, 0.5, 1.0)


def choose(base, delta, reference):
    expected = reference.argmax(-1, keepdim=True)
    teacher_prob = reference.softmax(-1)
    trace = []
    for alpha in SCALES:
        logits = base + alpha * delta
        rank = 1 + (logits > logits.gather(-1, expected)).sum(-1)
        trace.append(
            dict(
                alpha=alpha,
                agreement=int((logits.argmax(-1, keepdim=True) == expected).sum()),
                top100=int((rank <= 100).sum()),
                kl=float(
                    F.kl_div(
                        logits.log_softmax(-1), teacher_prob, reduction="batchmean"
                    )
                ),
            )
        )
    chosen = max(
        (r for r in trace if r["top100"] >= trace[0]["top100"]),
        key=lambda r: (r["agreement"], -r["kl"], -r["alpha"]),
    )
    return chosen["alpha"], trace


@contextmanager
def attach(model, stage, weight, bias, alpha):
    if alpha == 0:
        yield
        return

    middle = []

    def capture(_module, _inputs, output):
        value = output[0] if isinstance(output, tuple) else output
        middle[:] = [model.transformer.ln_f(value)]

    def correct(_module, inputs):
        final = inputs[0]
        source = middle.pop()[:, -final.shape[1] :] if stage == "middle" else final
        return (final + alpha * (source @ weight + bias),)

    hooks = [model.lm_head.register_forward_pre_hook(correct)]
    if stage == "middle":
        hooks.append(model.transformer.h[2].register_forward_hook(capture))
    try:
        yield
    finally:
        for hook in hooks:
            hook.remove()


def generation(model, prompts, expected):
    rows = []
    for prompt, ref in zip(prompts, expected, strict=True):
        got, err, agree, cache_bytes, _ = decode(model, prompt, 6)
        prefix = next(
            (i for i, (a, b) in enumerate(zip(got, ref, strict=True)) if a != b), 6
        )
        rows.append(
            dict(
                tokens=got,
                teacher_tokens=ref,
                prefix=prefix,
                cache_error=err,
                cache_matches=agree,
                cache_bytes=cache_bytes,
            )
        )
    return rows


@t.inference_mode()
def run(source, corpus, weights, output, seed):
    tok, teacher, model, data, hashes, states, targets = collect(
        source, corpus, weights, seed
    )
    validation, reference = (model.lm_head(target) for target in targets[1:])
    actual = data[2][:, 1:].flatten()
    final = [part["final"] for part in states]
    base_val = model.lm_head(final[1])
    base_test = model.lm_head(final[2])
    prompts = [tok(group[0], return_tensors="pt").input_ids for group in PROMPTS]
    expected = [decode(teacher, p, 6)[0] for p in prompts]
    results = dict(baseline=compare(base_test, reference, actual, final[2], targets[2]))
    results["baseline"]["generation"] = generation(model, prompts, expected)
    for stage in ("middle", "final"):
        train, val, test = (part[stage] for part in states)
        weight, bias, fit = probe(
            train, targets[0] - final[0], val, targets[1] - final[1]
        )
        alpha, trace = choose(base_val, model.lm_head(val @ weight + bias), validation)
        hidden = final[2] + alpha * (test @ weight + bias)
        results[stage] = compare(
            model.lm_head(hidden), reference, actual, hidden, targets[2]
        )
        results[stage]["fit"] = dict(ridge=fit, alpha=alpha, validation=trace)
        with attach(model, stage, weight, bias, alpha):
            probe_inputs = data[2][:2, :-1]
            actual_logits = model(probe_inputs, use_cache=False).logits.flatten(0, 1)
            t.testing.assert_close(
                actual_logits,
                model.lm_head(hidden[:32])
                if alpha == 0
                else F.linear(hidden[:32], model.lm_head.weight),
                atol=4e-4,
                rtol=5e-5,
            )
            results[stage]["generation"] = generation(model, prompts, expected)

    with weights.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    result = dict(
        seed=seed,
        checkpoint=digest,
        windows=hashes,
        teacher=reference.argmax(-1).tolist(),
        actual=actual.tolist(),
        results=results,
    )
    (output / f"{seed}.json").write_text(
        json.dumps(result, separators=(",", ":")) + chr(10)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("source", "corpus", "weights", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    t.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / f"{args.seed}.json").exists():
        parser.error("seed already recorded")
    run(args.source, args.corpus, args.weights, args.output, args.seed)
