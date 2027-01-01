"""Compare equal trainable budgets at the readout and shared middle blocks."""

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path
from time import perf_counter

import torch as t
from torch.nn import functional as F
from transformers import AutoTokenizer, GPT2LMHeadModel

from .gpt2_distill import attach_adapters, fold_adapters, windows
from .gpt2_generation_gate import generate, prefixes
from .gpt2_matched_routing import load_student
from .gpt2_output_readout import winner_hinge
from .gpt2_pilot import PROMPTS
from .gpt2_residual_readout import attach
from .gpt2_state_probes import compare


def fit_budgets(
    predict,
    parameters,
    train_ref,
    val_ref,
    schedule,
    budgets,
    on_step=None,
    loss_weights=None,
    auxiliary_loss=None,
    learning_rate=0.001,
    validation_interval=3,
):
    opt = t.optim.AdamW(parameters, lr=learning_rate, weight_decay=0.0)
    probabilities = val_ref.softmax(-1)
    labels = val_ref.argmax(-1)
    trace, best, outcomes = [], None, {}
    start = perf_counter()
    for step in range(len(schedule) + 1):
        if step % validation_interval == 0:
            with t.no_grad():
                logits = predict("validation", slice(None))
                kl = float(
                    F.kl_div(
                        logits.log_softmax(-1), probabilities, reduction="batchmean"
                    )
                    / logits.shape[1]
                )
                agreement = int((logits.argmax(-1) == labels).sum())
            trace.append(dict(step=step, agreement=agreement, kl=kl))
            key = (agreement, -kl, -step)
            if kl <= trace[0]["kl"] and (best is None or key > best[0]):
                best = (key, [p.detach().clone() for p in parameters])
        if step in budgets:
            outcomes[step] = (
                dict(
                    selected=-best[0][2],
                    validation=list(trace),
                    trainable_parameters=sum(p.numel() for p in parameters),
                    seconds=perf_counter() - start,
                ),
                best[1],
            )
        if step < len(schedule):
            if on_step is not None:
                on_step(step)
            ix = schedule[step]
            logits = predict("train", ix).flatten(0, 1)
            target = train_ref[ix].flatten(0, 1)
            weights = loss_weights(step, ix) if loss_weights is not None else None
            if weights is None:
                loss = F.cross_entropy(logits, target.softmax(-1))
                loss += 0.25 * winner_hinge(logits, target.argmax(-1))
            else:
                ce = F.cross_entropy(logits, target.softmax(-1), reduction="none")
                hinge = winner_hinge(logits, target.argmax(-1), per_token=True)
                weights = weights.flatten()
                loss = ((ce + 0.25 * hinge) * weights).sum() / weights.sum()
            if auxiliary_loss is not None:
                loss = loss + auxiliary_loss(ix)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return outcomes


def restore(parameters, values):
    with t.no_grad():
        for p, snapshot in zip(parameters, values, strict=True):
            p.copy_(snapshot)


def fit(predict, parameters, train_ref, val_ref, seed):
    rng = t.Generator().manual_seed(seed)
    schedule = [t.randint(len(train_ref), (2,), generator=rng) for _ in range(12)]
    report, values = fit_budgets(
        predict, parameters, train_ref, val_ref, schedule, (12,)
    )[12]
    restore(parameters, values)
    report.pop("seconds")
    return report


def generate_cases(model, groups, expected):
    recorded = {}
    for name, batch in groups.items():
        cases = []
        for prompt, ref in zip(batch, expected[name], strict=True):
            event = generate(model, prompt, audit=True)
            event["prefixes"] = prefixes(event["tokens"], ref)
            cases.append(event)
        recorded[name] = cases
    return recorded


def prepare(source, corpus, weights, seed):
    tok = AutoTokenizer.from_pretrained(source, local_files_only=True)
    teacher = (
        GPT2LMHeadModel.from_pretrained(
            source, local_files_only=True, attn_implementation="eager"
        )
        .eval()
        .requires_grad_(False)
    )
    model = load_student(source, weights).requires_grad_(False)
    names = ("train", "validation", "test")
    data = {
        name: windows(corpus, tok, name, seed + i * 10000, n)
        for i, (name, n) in enumerate(zip(names, (64, 12, 24), strict=True))
    }
    hashes = {
        name: [hashlib.sha256(row.numpy().tobytes()).hexdigest() for row in part]
        for name, part in data.items()
    }
    assert not any(set(a) & set(b) for a, b in combinations(hashes.values(), 2))
    groups = dict(
        wiki=[data["test"][:, :8]],
        hand=[tok(group[0], return_tensors="pt").input_ids for group in PROMPTS],
    )
    with t.no_grad():
        teacher_states = {
            k: teacher.transformer(x[:, :-1], use_cache=False).last_hidden_state
            for k, x in data.items()
        }
        refs = {k: teacher.lm_head(h) for k, h in teacher_states.items()}
        expected = {
            k: [generate(teacher, p)["tokens"] for p in prompts]
            for k, prompts in groups.items()
        }
    return model, data, hashes, groups, expected, teacher_states, refs


def run(source, corpus, weights, output, seed):
    model, data, hashes, groups, expected, teacher_states, refs = prepare(
        source, corpus, weights, seed
    )
    actual = data["test"][:, 1:].flatten()
    with t.no_grad():
        cached = {
            k: model.transformer(x[:, :-1], use_cache=False).last_hidden_state
            for k, x in data.items()
        }
        base_val = model.lm_head(cached["validation"])
    target = refs["test"].flatten(0, 1)
    t.manual_seed(seed + 5000)
    d = model.config.n_embd
    left = t.nn.Parameter(t.empty(d, 256).normal_(std=0.005))
    right = t.nn.Parameter(t.zeros(256, d))
    offset = t.zeros(d)

    def readout(part, idx):
        hidden = cached[part][idx]
        return model.lm_head(hidden + (hidden @ left) @ right)

    with t.no_grad():
        t.testing.assert_close(
            readout("validation", slice(None)), base_val, atol=0, rtol=0
        )
    start = perf_counter()
    readout_fit = fit(readout, [left, right], refs["train"], refs["validation"], seed)
    readout_fit["seconds"] = perf_counter() - start
    results = {}
    with t.inference_mode():
        base_h = cached["test"].flatten(0, 1)
        results["baseline"] = compare(
            model.lm_head(base_h),
            target,
            actual,
            base_h,
            teacher_states["test"].flatten(0, 1),
        )
        results["baseline"].update(
            fit=None, generation=generate_cases(model, groups, expected)
        )
        weight = left @ right
        h = base_h + base_h @ weight
        results["readout"] = compare(
            model.lm_head(h), target, actual, h, teacher_states["test"].flatten(0, 1)
        )
        with attach(model, "final", weight, offset, 1.0):
            sample = model(data["test"][:2, :-1], use_cache=False).logits.flatten(0, 1)
            t.testing.assert_close(
                sample, F.linear(h[:32], model.lm_head.weight), atol=4e-4, rtol=5e-5
            )
            results["readout"].update(
                fit=readout_fit, generation=generate_cases(model, groups, expected)
            )

    t.manual_seed(seed + 5000)
    blocks = model.transformer.h
    attached = attach_adapters(blocks[1:3], True, rank=16) + attach_adapters(
        blocks[3:5], True, rank=16
    )
    params = [p for p in model.parameters() if p.requires_grad]
    assert sum(p.numel() for p in params) == readout_fit["trainable_parameters"]

    def middle(part, idx):
        return model(data[part][idx, :-1], use_cache=False).logits

    with t.no_grad():
        t.testing.assert_close(
            middle("validation", slice(None)), base_val, atol=0, rtol=0
        )
    start = perf_counter()
    middle_fit = fit(middle, params, refs["train"], refs["validation"], seed)
    middle_fit["seconds"] = perf_counter() - start
    with t.inference_mode():
        sample = middle("validation", slice(0, 2))
        fold_adapters(attached)
        t.testing.assert_close(
            middle("validation", slice(0, 2)), sample, atol=4e-4, rtol=5e-5
        )
        for i in (1, 3):
            assert {id(p) for p in blocks[i].parameters()} == {
                id(p) for p in blocks[i + 1].parameters()
            }
        h = model.transformer(
            data["test"][:, :-1], use_cache=False
        ).last_hidden_state.flatten(0, 1)
        results["middle"] = compare(
            model.lm_head(h), target, actual, h, teacher_states["test"].flatten(0, 1)
        )
        results["middle"].update(
            fit=middle_fit, generation=generate_cases(model, groups, expected)
        )
    with weights.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    record = dict(
        seed=seed,
        checkpoint=digest,
        windows=hashes,
        teacher=target.argmax(-1).tolist(),
        actual=actual.tolist(),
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
    args = parser.parse_args()
    t.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / f"{args.seed}.json").exists():
        parser.error("seed already recorded")
    run(args.source, args.corpus, args.weights, args.output, args.seed)
