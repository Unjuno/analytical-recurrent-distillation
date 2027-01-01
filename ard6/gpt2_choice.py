"""Test a matched teacher-top-token term in shared GPT-2 distillation."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from hashlib import sha256

import torch as t
from transformers import AutoTokenizer, GPT2LMHeadModel

from .gpt2_distill import fit_pair, score, teacher_states, windows
from .gpt2_e2e import train_logits
from .gpt2_pilot import PROMPTS, anchored_six_boundaries, decode, paired_stage


def run(
    source,
    corpus,
    output,
    seed,
    weights_path,
    calls=6,
    anchored=False,
    steps=12,
    train_windows=32,
    early_span=5,
    allocation=None,
    rank=16,
):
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
            (("train", train_windows), ("validation", 8), ("test", 24))
        )
    ]
    offset = int(anchored)
    boundaries = tuple((12 * i + calls // 2) // calls for i in range(calls))
    if anchored:
        boundaries = (
            anchored_six_boundaries(early_span, allocation or (2, 2))
            if calls == 6
            else (1, 3, 4, 6, 8, 10, 11)
        )
    cache = (
        teacher_states(teacher, train[:, :-1], boundaries),
        teacher_states(teacher, val[:, :-1], boundaries),
    )
    with t.no_grad():
        targets = []
        for tokens in (train, val, test):
            if len(tokens) <= 32:
                targets.append(teacher(tokens[:, :-1], use_cache=False).logits)
                continue
            logits = t.empty(
                (len(tokens), tokens.shape[1] - 1, teacher.config.vocab_size),
                dtype=teacher.dtype,
            )
            for start in range(0, len(tokens), 16):
                part = tokens[start : start + 16, :-1]
                logits[start : start + len(part)] = teacher(
                    part, use_cache=False
                ).logits
            targets.append(logits)
    model = (
        paired_stage(
            teacher,
            True,
            calls,
            anchored=anchored,
            early_span=early_span,
            allocation=allocation,
        )
        .eval()
        .requires_grad_(False)
    )
    local_training = []
    for group in range((calls - 2 * offset) // 2):
        t.manual_seed(seed + group)
        local_training.append(
            fit_pair(
                model,
                group,
                *cache,
                True,
                seed,
                24,
                offset=offset,
                allocation=allocation,
                rank=rank,
            )
        )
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
        steps,
        hard=True,
        rank=rank,
        offset=offset,
        allocation=allocation,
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
                calls=calls,
                steps=steps,
                train_windows=train_windows,
                early_span=early_span,
                allocation=allocation,
                adapter_rank=rank,
                local_training=local_training,
                teacher_boundaries=boundaries,
                window_hashes={
                    name: sha256(v.numpy().tobytes()).hexdigest()
                    for name, v in (
                        ("train", train),
                        ("first32", train[:32]),
                        ("validation", val),
                        ("test", test),
                    )
                },
                anchored=anchored,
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
    parser.add_argument("--calls", type=int, choices=(6, 8), default=6)
    parser.add_argument("--anchored", action="store_true")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--train-windows", type=int, default=32)
    parser.add_argument("--early-span", type=int, choices=(4, 5), default=5)
    parser.add_argument("--early-three", action="store_true")
    parser.add_argument("--adapter-rank", type=int, default=16)
    args = parser.parse_args()
    if args.adapter_rank < 1:
        parser.error("--adapter-rank must be positive")
    if args.early_three and not (args.calls == 6 and args.anchored):
        parser.error("--early-three requires anchored six-call mode")
    if args.early_span != 5 and not (args.calls == 6 and args.anchored):
        parser.error("--early-span requires anchored six-call mode")
    if args.train_windows < 4:
        parser.error("at least four training windows are required")
    if args.steps < 0:
        parser.error("steps must be nonnegative")
    t.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / f"{args.seed}.json").exists():
        parser.error("seed already recorded")
    run(
        args.source,
        args.corpus,
        args.output,
        args.seed,
        args.weights,
        args.calls,
        args.anchored,
        args.steps,
        args.train_windows,
        args.early_span,
        (3, 1) if args.early_three else None,
        args.adapter_rank,
    )
