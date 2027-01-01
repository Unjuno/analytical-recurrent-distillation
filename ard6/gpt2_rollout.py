"""Compare fixed student-generated suffixes with matched corpus continuations."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch as t
from transformers import AutoTokenizer, GPT2LMHeadModel

from .gpt2_distill import score, windows
from .gpt2_e2e import train_logits
from .gpt2_pilot import PROMPTS, decode, paired_stage


@t.inference_mode()
def rollouts(model, tokens):
    prefix = tokens[:, :9]
    output = model(prefix, use_cache=True, logits_to_keep=1)
    suffix = []
    for index in range(8):
        token = output.logits[:, -1:].argmax(-1)
        suffix.append(token)
        if index < 7:
            output = model(
                token,
                past_key_values=output.past_key_values,
                use_cache=True,
                logits_to_keep=1,
            )
    return t.cat((prefix, *suffix), dim=1)


def run(source, corpus, weights, output, seed):
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    teacher = (
        GPT2LMHeadModel.from_pretrained(
            source, local_files_only=True, attn_implementation="eager"
        )
        .eval()
        .requires_grad_(False)
    )
    base = paired_stage(teacher, True, 6, anchored=True).eval().requires_grad_(False)
    base.load_state_dict(t.load(weights, weights_only=True))
    train, val, test = [
        windows(corpus, tokenizer, name, 1701 + i * 10000, count)
        for i, (name, count) in enumerate(
            (("train", 32), ("validation", 8), ("test", 24))
        )
    ]
    prepared = {}
    with t.no_grad():
        # Clone outside inference mode before reusing token indices in autograd.
        rollout_train = rollouts(base, train).clone()
        rollout_test = rollouts(base, test).clone()
        for name, tokens in (
            ("train_corpus", train),
            ("train_rollout", rollout_train),
            ("validation", val),
            ("test_corpus", test),
            ("test_rollout", rollout_test),
        ):
            prepared[name] = teacher(tokens[:, :-1], use_cache=False).logits
    prompts = [tokenizer(group[0], return_tensors="pt").input_ids for group in PROMPTS]
    refs = [decode(teacher, p, 8)[0] for p in prompts]
    rows = {}
    for name, data in (("corpus", train), ("rollout", rollout_train)):
        model = copy.deepcopy(base)
        t.manual_seed(seed + 5000)
        start = perf_counter()
        train_result = train_logits(
            model,
            data[:, :-1],
            prepared[f"train_{name}"],
            val[:, :-1],
            prepared["validation"],
            True,
            seed,
            16,
            hard=True,
            offset=1,
        )
        seconds = perf_counter() - start
        generation = []
        for prompt, ref in zip(prompts, refs):
            got, error, agree, cache_bytes, _ = decode(model, prompt, 8)
            prefix = next((k for k, (a, b) in enumerate(zip(got, ref)) if a != b), 8)
            generation.append(
                dict(
                    tokens=got,
                    teacher_tokens=ref,
                    prefix=prefix,
                    cache_error=error,
                    cache_agreement=agree,
                    cache_bytes=cache_bytes,
                )
            )
        rows[name] = dict(
            training=train_result,
            seconds=seconds,
            generation=generation,
            corpus=score(model, prepared["test_corpus"], test),
            rollout=score(model, prepared["test_rollout"], rollout_test),
        )
    with weights.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    data = dict(
        seed=seed,
        checkpoint_sha256=digest,
        results=rows,
        train_suffix_changes=int((train[:, 9:] != rollout_train[:, 9:]).sum()),
        train_rollout_hash=hashlib.sha256(rollout_train.numpy().tobytes()).hexdigest(),
        test_rollout_hash=hashlib.sha256(rollout_test.numpy().tobytes()).hexdigest(),
    )
    (output / f"{seed}.json").write_text(json.dumps(data, indent=2) + "\n")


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
