"""Replay frozen GPT-2 margins and compare routing policies at equal counts."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch as t
from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel

from .gpt2_distill import windows


def load_student(source, weights):
    config = copy.deepcopy(GPT2Config.from_pretrained(source, local_files_only=True))
    config.n_layer = 6
    config._attn_implementation = "eager"
    model = GPT2LMHeadModel(config).eval()
    blocks = model.transformer.h
    for start in (1, 3):
        for name, parameter in blocks[start].named_parameters():
            parent, _, key = name.rpartition(".")
            blocks[start + 1].get_submodule(parent).register_parameter(key, parameter)
    model.load_state_dict(t.load(weights, weights_only=True))
    return model


@t.inference_mode()
def run(source, corpus, weights, prior, output, seed):
    path = prior / f"{seed}.json"
    raw = path.read_bytes()
    evidence = json.loads(raw)
    with weights.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    assert evidence["seed"] == seed and evidence["checkpoint"] == digest
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    model = load_student(source, weights)
    rows = windows(corpus, tokenizer, "test", seed + 20000, 24)
    hashes = [hashlib.sha256(row.numpy().tobytes()).hexdigest() for row in rows]
    assert hashes == evidence["windows"]["test"]
    ids, margins = [], []
    for batch in rows.split(4):
        logits = model(batch[:, :-1], use_cache=False).logits
        top = logits.topk(2).values
        ids.extend(logits.argmax(-1).flatten().tolist())
        margins.extend((top[..., 0] - top[..., 1]).flatten().tolist())
    assert ids == evidence["results"]["baseline"]["ids"]
    result = dict(
        seed=seed,
        checkpoint=digest,
        fit_sha256=hashlib.sha256(raw).hexdigest(),
        baseline_ids=ids,
        margins=margins,
    )
    (output / f"{seed}.json").write_text(
        json.dumps(result, separators=(",", ":")) + chr(10)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("source", "corpus", "weights", "prior", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    t.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / f"{args.seed}.json").exists():
        parser.error("seed already recorded")
    run(args.source, args.corpus, args.weights, args.prior, args.output, args.seed)
