"""Test a matched teacher-top-token term in shared GPT-2 distillation."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch as t
from transformers import AutoTokenizer, GPT2LMHeadModel

from .gpt2_distill import fit_pair, score, teacher_states, windows
from .gpt2_e2e import train_logits
from .gpt2_pilot import PROMPTS, decode, six_stage


def run(source, corpus, output, seed, weights_path):
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    teacher = (
        GPT2LMHeadModel.from_pretrained(
            source, local_files_only=True, attn_implementation="eager"
        )
        .eval()
        .requires_grad_(False)
    )
    train, val, test = [
        windows(corpus, tokenizer, name, seed + i * 10000, count)
        for i, (name, count) in enumerate(
            (("train", 32), ("validation", 8), ("test", 24))
        )
    ]
    cache = teacher_states(teacher, train[:, :-1]), teacher_states(teacher, val[:, :-1])
    with t.no_grad():
        targets = [
            teacher(x[:, :-1], use_cache=False).logits for x in (train, val, test)
        ]
    model = six_stage(teacher, True).eval().requires_grad_(False)
    for group in range(3):
        t.manual_seed(seed + group)
        fit_pair(model, group, *cache, True, seed, 24)
    local = score(model, targets[2], test)
    t.manual_seed(seed + 5000)
    start = perf_counter()
    training = train_logits(
        model,
        train[:, :-1],
        targets[0],
        val[:, :-1],
        targets[1],
        True,
        seed,
        12,
        hard=True,
    )
    seconds = perf_counter() - start
    trained = score(model, targets[2], test)
    generation = []
    for group in PROMPTS:
        prompt = tokenizer(group[0], return_tensors="pt").input_ids
        ref = decode(teacher, prompt, 8)[0]
        ids, error, match, storage, _ = decode(model, prompt, 8)
        prefix = next((i for i, (a, b) in enumerate(zip(ids, ref)) if a != b), 8)
        generation.append(
            dict(
                tokens=ids,
                teacher_tokens=ref,
                prefix=prefix,
                cache_error=error,
                cache_agreement=match,
                cache_bytes=storage,
            )
        )
    if weights_path is not None:
        weights_path.parent.mkdir(parents=True, exist_ok=True)
        t.save(model.state_dict(), weights_path)
    (output / f"{seed}.json").write_text(
        json.dumps(
            dict(
                seed=seed,
                local=local,
                trained=trained,
                training=training,
                seconds=seconds,
                generation=generation,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("source", "corpus", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    t.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / f"{args.seed}.json").exists():
        parser.error("seed already recorded")
    run(args.source, args.corpus, args.output, args.seed, args.weights)
