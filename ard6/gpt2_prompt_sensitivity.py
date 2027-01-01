"""Hold residual fits fixed while changing GPT-2 prompt family and context."""

import argparse
import hashlib
import json
from pathlib import Path

import torch as t

from .gpt2_distill import windows
from .gpt2_generation_gate import generate, prefixes
from .gpt2_pilot import PROMPTS
from .gpt2_residual_readout import attach
from .gpt2_state_probes import collect, probe


@t.inference_mode()
def run(source, corpus, weights, fits, output, seed):
    path = fits / f"{seed}.json"
    fit_bytes = path.read_bytes()
    prior = json.loads(fit_bytes)
    tokenizer, teacher, model, _, hashes, states, targets = collect(
        source, corpus, weights, seed
    )
    with weights.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    assert prior["checkpoint"] == digest and prior["windows"] == hashes
    train, val = (state["final"] for state in states[:2])
    weight, bias, ridge = probe(train, targets[0] - train, val, targets[1] - val)
    assert ridge["selected"] == prior["fit"]["selected"]
    for a, b in zip(ridge["validation"], prior["fit"]["validation"], strict=True):
        assert a["penalty"] == b["penalty"]
        assert abs(a["mse"] - b["mse"]) < 1e-5

    # The corpus contexts end at the same token, so longer prompts add only left history.
    corpus_tokens = windows(corpus, tokenizer, "test", seed + 20100, 16)
    corpus_hashes = [
        hashlib.sha256(row.numpy().tobytes()).hexdigest() for row in corpus_tokens
    ]
    assert not set(corpus_hashes) & {h for part in hashes.values() for h in part}
    groups = {f"wiki{n}": [corpus_tokens[:, 16 - n : 16]] for n in (4, 8, 16)}
    for i, examples in enumerate(PROMPTS, 1):
        groups[f"prompt{i}"] = [
            tokenizer(p, return_tensors="pt").input_ids for p in examples
        ]
    alphas = prior["alphas"]
    results = {}
    for group, batches in groups.items():
        reference = [generate(teacher, batch)["tokens"] for batch in batches]
        generated = {}
        for alpha in sorted(set(alphas.values())):
            with attach(model, "final", weight, bias, alpha):
                samples = [generate(model, batch, audit=True) for batch in batches]
            for sample, expected in zip(samples, reference, strict=True):
                sample["prefixes"] = prefixes(sample["tokens"], expected)
            generated[str(alpha)] = samples
        results[group] = dict(
            teacher=reference,
            results=generated,
            lengths=[batch.shape[1] for batch in batches],
        )
    evidence = dict(
        seed=seed,
        checkpoint=digest,
        fit_sha256=hashlib.sha256(fit_bytes).hexdigest(),
        alphas=alphas,
        corpus_hashes=corpus_hashes,
        results=results,
    )
    (output / f"{seed}.json").write_text(
        json.dumps(evidence, separators=(",", ":")) + chr(10)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("source", "corpus", "weights", "fits", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    t.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / f"{args.seed}.json").exists():
        parser.error("seed already recorded")
    run(args.source, args.corpus, args.weights, args.fits, args.output, args.seed)
