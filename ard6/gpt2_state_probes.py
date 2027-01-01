"""Read teacher token information from frozen recurrent GPT-2 states."""

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import torch as t
from torch.nn import functional as F
from transformers import AutoTokenizer, GPT2LMHeadModel

from .gpt2_distill import windows
from .gpt2_pilot import paired_stage


RIDGES = (0.01, 0.1, 1.0, 10.0)


def probe(train, target, validation, validation_target):
    """Fit a centered affine map with relative ridge penalties."""
    xm, ym = train.mean(0), target.mean(0)
    x, y = train - xm, target - ym
    gram = x.T @ x / len(x)
    cross = x.T @ y / len(x)
    scale = gram.diag().mean()
    eye = t.eye(x.shape[-1], device=x.device, dtype=x.dtype)
    best = None
    history = []
    for penalty in RIDGES:
        weight = t.linalg.solve(gram + penalty * scale * eye, cross)
        value = float(F.mse_loss((validation - xm) @ weight + ym, validation_target))
        history.append(dict(penalty=penalty, mse=value))
        if best is None or value < best[0]:
            best = (value, penalty, weight)
    return best[2], ym - xm @ best[2], dict(selected=best[1], validation=history)


def compare(logits, reference, target, hidden, teacher_hidden):
    expected = reference.argmax(-1)
    predicted = logits.argmax(-1)
    rank = 1 + (logits > logits.gather(-1, expected[:, None])).sum(-1)
    return dict(
        ids=predicted.tolist(),
        rank=rank.tolist(),
        nll=float(F.cross_entropy(logits, target)),
        kl=float(
            F.kl_div(
                logits.log_softmax(-1), reference.softmax(-1), reduction="batchmean"
            )
        ),
        hidden_mse=float(F.mse_loss(hidden, teacher_hidden)),
    )


@t.inference_mode()
def collect(source, corpus, weights, seed):
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    teacher = GPT2LMHeadModel.from_pretrained(
        source, local_files_only=True, attn_implementation="eager"
    ).eval()
    model = paired_stage(teacher, True, 6, anchored=True)
    model.load_state_dict(t.load(weights, weights_only=True))
    names = ("train", "validation", "test")
    data = [
        windows(corpus, tokenizer, name, seed + offset * 10000, count)
        for offset, (name, count) in enumerate(zip(names, (64, 12, 24), strict=True))
    ]
    hashes = {
        name: [hashlib.sha256(row.numpy().tobytes()).hexdigest() for row in part]
        for name, part in zip(names, data, strict=True)
    }
    assert all(not set(a) & set(b) for a, b in combinations(hashes.values(), 2))
    states, targets = [], []
    for tokens in data:
        inputs = tokens[:, :-1]
        target = teacher.transformer(inputs, use_cache=False).last_hidden_state.flatten(
            0, 1
        )
        student = model.transformer(inputs, use_cache=False, output_hidden_states=True)
        states.append(
            dict(
                middle=model.transformer.ln_f(student.hidden_states[3]).flatten(0, 1),
                late=model.transformer.ln_f(student.hidden_states[5]).flatten(0, 1),
                final=student.last_hidden_state.flatten(0, 1),
            )
        )
        targets.append(target)

    return tokenizer, teacher, model, data, hashes, states, targets


@t.inference_mode()
def run(source, corpus, weights, output, seed):
    _, _, model, data, hashes, states, targets = collect(source, corpus, weights, seed)
    reference = model.lm_head(targets[2])
    actual_tokens = data[2][:, 1:].flatten()
    final = states[2]["final"]
    results = dict(
        baseline=compare(
            model.lm_head(final), reference, actual_tokens, final, targets[2]
        )
    )
    for stage in states[0]:
        train, validation, test = (part[stage] for part in states)
        weight, bias, fit = probe(train, targets[0], validation, targets[1])
        filtered = test @ weight + bias
        row = compare(
            model.lm_head(filtered), reference, actual_tokens, filtered, targets[2]
        )
        row["fit"] = fit
        results[stage] = row

    with weights.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    result = dict(
        seed=seed,
        checkpoint=digest,
        windows=hashes,
        teacher=reference.argmax(-1).tolist(),
        actual=actual_tokens.tolist(),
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
