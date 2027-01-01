"""Factorially vary data-pool size and update count for shared GPT-2 adapters."""

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import torch as t
from transformers import AutoTokenizer, GPT2LMHeadModel

from .gpt2_distill import attach_adapters, fold_adapters, windows
from .gpt2_generation_gate import generate
from .gpt2_matched_routing import load_student
from .gpt2_pilot import PROMPTS
from .gpt2_rollout import rollouts
from .gpt2_state_probes import compare
from .gpt2_update_placement import fit_budgets, generate_cases, restore


def diversity_schedules(seed):
    rng = t.Generator().manual_seed(seed)
    order = t.randperm(128, generator=rng)
    common, fresh = order[:24], order[24:48]
    # Use the same second-half ordering on both arms.
    second = t.randperm(24, generator=rng)
    return {
        "repeat": list(t.cat((common, common[second])).split(2)),
        "novel": list(t.cat((common, fresh[second])).split(2)),
    }


def run(source, corpus, weights, output, seed, diversity=False, fork_rollout=False):
    tok = AutoTokenizer.from_pretrained(source, local_files_only=True)
    teacher = (
        GPT2LMHeadModel.from_pretrained(
            source, local_files_only=True, attn_implementation="eager"
        )
        .eval()
        .requires_grad_(False)
    )
    data = {
        name: windows(corpus, tok, name, seed + i * 10000, n)
        for i, (name, n) in enumerate(
            (("train", 128), ("validation", 12), ("test", 24))
        )
    }
    hashes = {
        name: [hashlib.sha256(row.numpy().tobytes()).hexdigest() for row in part]
        for name, part in data.items()
    }
    assert not any(set(a) & set(b) for a, b in combinations(hashes.values(), 2))
    actual = data["test"][:, 1:].flatten()
    groups = dict(
        wiki=[data["test"][:, :8]],
        hand=[tok(g[0], return_tensors="pt").input_ids for g in PROMPTS],
    )

    schedules = {}
    for size in (32, 128):
        rng = t.Generator().manual_seed(seed)
        schedules[size] = [t.randint(size, (2,), generator=rng) for _ in range(24)]
    if diversity:
        schedules = diversity_schedules(seed)
    if fork_rollout:
        schedules = {"rollout": diversity_schedules(seed)["novel"]}
    used = sorted(
        {int(i) for schedule in schedules.values() for batch in schedule for i in batch}
    )
    with t.no_grad():
        val_ref = teacher(data["validation"][:, :-1], use_cache=False).logits
        end = teacher.transformer(
            data["test"][:, :-1], use_cache=False
        ).last_hidden_state.flatten(0, 1)
        target = teacher.lm_head(end)
        train_ref = {}
        label_indices = (
            sorted({int(i) for batch in schedules["rollout"][:12] for i in batch})
            if fork_rollout
            else used
        )
        for chunk in t.tensor(label_indices).split(4):
            states = teacher(data["train"][chunk, :-1], use_cache=False).logits
            train_ref.update(
                {int(i): value for i, value in zip(chunk, states, strict=True)}
            )
        expected = {
            k: [generate(teacher, p)["tokens"] for p in prompts]
            for k, prompts in groups.items()
        }
        base = load_student(source, weights).requires_grad_(False)
        h = base.transformer(
            data["test"][:, :-1], use_cache=False
        ).last_hidden_state.flatten(0, 1)
        baseline = compare(base.lm_head(h), target, actual, h, end)
        baseline.update(fit=None, generation=generate_cases(base, groups, expected))
    del base
    if not fork_rollout:
        del teacher
    rollout_audit = None

    results = dict(baseline=baseline)
    for size, schedule in schedules.items():
        model = load_student(source, weights).requires_grad_(False)
        blocks = model.transformer.h
        t.manual_seed(seed + 5000)
        attached = attach_adapters(blocks[1:3], True, rank=16) + attach_adapters(
            blocks[3:5], True, rank=16
        )
        params = [p for p in model.parameters() if p.requires_grad]
        unique = sorted({int(i) for batch in schedule for i in batch})
        indices = {value: index for index, value in enumerate(unique)}
        tokens = {"train": data["train"][unique], "validation": data["validation"]}
        local = [t.tensor([indices[int(i)] for i in batch]) for batch in schedule]

        def predict(part, index):
            return model(tokens[part][index, :-1], use_cache=False).logits

        if fork_rollout:
            labels = val_ref.new_empty((len(unique), *val_ref.shape[1:]))
            for window, ref in train_ref.items():
                labels[indices[window]].copy_(ref)
        else:
            labels = t.stack([train_ref[i] for i in unique])

        @t.no_grad()
        def replace_suffixes(step):
            nonlocal rollout_audit
            if step != 12:
                return
            held = t.cat(local[step:])
            original = tokens["train"][held]
            generated = t.cat([rollouts(model, chunk) for chunk in original.split(4)])
            assert t.equal(original[:, :9], generated[:, :9])
            for ix, batch in zip(held.split(4), generated.split(4), strict=True):
                labels[ix] = teacher(batch[:, :-1], use_cache=False).logits
            tokens["train"][held] = generated
            rollout_audit = dict(
                at_step=step,
                corpus_tokens=original.tolist(),
                generated_tokens=generated.tolist(),
                changed_supervised_histories=int(
                    (original[:, 9:-1] != generated[:, 9:-1]).sum()
                ),
            )

        fitted = fit_budgets(
            predict,
            params,
            labels,
            val_ref,
            local,
            (12, 24),
            on_step=replace_suffixes if fork_rollout else None,
        )
        with t.inference_mode():
            evaluated = {}
            for budget, (report, values) in fitted.items():
                report["draws"] = [batch.tolist() for batch in schedule[:budget]]
                chosen = report["selected"]
                if chosen not in evaluated:
                    restore(params, values)
                    before = predict("validation", slice(0, 2))
                    folded = load_student(source, weights).requires_grad_(False)
                    # Rebuild the identical tied factors before folding the selected copy.
                    fblocks = folded.transformer.h
                    fad = attach_adapters(
                        fblocks[1:3], True, rank=16
                    ) + attach_adapters(fblocks[3:5], True, rank=16)
                    restore([p for p in folded.parameters() if p.requires_grad], values)
                    fold_adapters(fad)
                    t.testing.assert_close(
                        folded(data["validation"][:2, :-1], use_cache=False).logits,
                        before,
                        atol=4e-4,
                        rtol=5e-5,
                    )
                    for i in (1, 3):
                        assert {id(p) for p in fblocks[i].parameters()} == {
                            id(p) for p in fblocks[i + 1].parameters()
                        }
                    hidden = folded.transformer(
                        data["test"][:, :-1], use_cache=False
                    ).last_hidden_state.flatten(0, 1)
                    result = compare(
                        folded.lm_head(hidden), target, actual, hidden, end
                    )
                    result["generation"] = generate_cases(folded, groups, expected)
                    evaluated[chosen] = result
                arm = (
                    f"{size}_steps{budget}"
                    if diversity
                    else f"pool{size}_steps{budget}"
                )
                results[arm] = dict(evaluated[chosen], fit=report)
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
    if fork_rollout:
        record["rollout_audit"] = rollout_audit
    (output / f"{seed}.json").write_text(
        json.dumps(record, separators=(",", ":")) + chr(10)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("source", "corpus", "weights", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("seed", type=int)
    schedule = parser.add_mutually_exclusive_group()
    schedule.add_argument("--diversity", action="store_true")
    schedule.add_argument("--fork-rollout", action="store_true")
    args = parser.parse_args()
    t.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / f"{args.seed}.json").exists():
        parser.error("seed already recorded")
    run(
        args.source,
        args.corpus,
        args.weights,
        args.output,
        args.seed,
        args.diversity or args.fork_rollout,
        args.fork_rollout,
    )
