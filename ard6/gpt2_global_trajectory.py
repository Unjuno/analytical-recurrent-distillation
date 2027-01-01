"""Add aligned intermediate supervision to global shared-middle GPT-2 training."""

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import torch as t
from torch.nn import functional as F
from transformers import AutoTokenizer, GPT2LMHeadModel

from .gpt2_distill import attach_adapters, fold_adapters, windows
from .gpt2_generation_gate import generate
from .gpt2_matched_routing import load_student
from .gpt2_pilot import PROMPTS, anchored_six_boundaries
from .gpt2_state_probes import compare
from .gpt2_update_placement import fit_budgets, generate_cases, restore

STUDENT_BOUNDARIES = (2, 3, 4, 5)
TEACHER_BOUNDARIES = anchored_six_boundaries(5)[1:]


def state_errors(states, targets, scales):
    return [
        F.mse_loss(x, y) / s for x, y, s in zip(states, targets, scales, strict=True)
    ]


@t.no_grad()
def reference(teacher, tokens):
    logits, layers, final = [], [], []
    for batch in tokens.split(4):
        out = teacher(batch[:, :-1], output_hidden_states=True, use_cache=False)
        logits.append(out.logits)
        layers.append([out.hidden_states[j] for j in TEACHER_BOUNDARIES])
        final.append(out.hidden_states[-1])
    aligned = [t.cat(x) for x in zip(*layers, strict=True)]
    return t.cat(logits), aligned, t.cat(final)


def run(source, corpus, weights, output, seed, fixed_step=False, latest_boundary=False):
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
        for i, (name, n) in enumerate((("train", 48), ("validation", 12), ("test", 24)))
    }
    hashes = {
        name: [hashlib.sha256(row.numpy().tobytes()).hexdigest() for row in batch]
        for name, batch in data.items()
    }
    assert not any(set(a) & set(b) for a, b in combinations(hashes.values(), 2))
    train_ref, train_aligned, _ = reference(teacher, data["train"])
    with t.no_grad():
        val_ref = teacher(data["validation"][:, :-1], use_cache=False).logits
    test_ref, test_aligned, final = reference(teacher, data["test"])
    scales = [layer.square().mean().clamp_min(1e-8) for layer in train_aligned]
    rng = t.Generator().manual_seed(seed)
    schedule = list(t.randperm(48, generator=rng).split(2))
    groups = {
        "wiki": [data["test"][:, :8]],
        "hand": [tok(g[0], return_tensors="pt").input_ids for g in PROMPTS],
    }
    actual = data["test"][:, 1:].flatten()
    expected = {
        k: [generate(teacher, p)["tokens"] for p in prompts]
        for k, prompts in groups.items()
    }
    del teacher

    def evaluate(model):
        with t.inference_mode():
            out = model(
                data["test"][:, :-1], use_cache=False, output_hidden_states=True
            )
            result = compare(
                out.logits.flatten(0, 1),
                test_ref.flatten(0, 1),
                actual,
                out.hidden_states[-1].flatten(0, 1),
                final.flatten(0, 1),
            )
            result["trajectory_nmse"] = [
                float(x)
                for x in state_errors(
                    [out.hidden_states[j] for j in STUDENT_BOUNDARIES],
                    test_aligned,
                    scales,
                )
            ]
            result["generation"] = generate_cases(model, groups, expected)
            return result

    base = load_student(source, weights).requires_grad_(False)
    results = {"baseline": evaluate(base)}
    results["baseline"]["fit"] = None
    del base
    objectives = {"output": (), "trajectory": tuple(range(len(scales)))}
    if latest_boundary:
        objectives["latest"] = (len(scales) - 1,)
        assert fixed_step

    def fit_arm(arm, supervised):
        model = load_student(source, weights).requires_grad_(False)
        blocks = model.transformer.h
        t.manual_seed(seed + 5000)
        attach_adapters(blocks[1:3], True, rank=16)
        attach_adapters(blocks[3:5], True, rank=16)
        params = [p for p in model.parameters() if p.requires_grad]
        captured = None

        def predict(part, idx):
            nonlocal captured
            capture = bool(supervised) and part == "train"
            out = model(
                data[part][idx, :-1], use_cache=False, output_hidden_states=capture
            )
            captured = out.hidden_states
            return out.logits

        def auxiliary(ix):
            return (
                0.25
                * t.stack(
                    state_errors(
                        [captured[STUDENT_BOUNDARIES[i]] for i in supervised],
                        [train_aligned[i][ix] for i in supervised],
                        [scales[i] for i in supervised],
                    )
                ).mean()
            )

        report, values = fit_budgets(
            predict,
            params,
            train_ref,
            val_ref,
            schedule,
            (24,),
            auxiliary_loss=auxiliary if supervised else None,
        )[24]
        snapshots = [(arm, values, report["selected"])]
        if fixed_step:
            terminal = [p.detach().clone() for p in params]
            snapshots.append((f"{arm}_step24", terminal, 24))
        evaluated = {}
        for name, selected_values, step in snapshots:
            if step not in evaluated:
                restore(params, selected_values)
                with t.inference_mode():
                    sample = predict("validation", slice(0, 2))
                    folded = load_student(source, weights).requires_grad_(False)
                    shared = folded.transformer.h
                    factors = attach_adapters(
                        shared[1:3], True, rank=16
                    ) + attach_adapters(shared[3:5], True, rank=16)
                    restore(
                        [p for p in folded.parameters() if p.requires_grad],
                        selected_values,
                    )
                    fold_adapters(factors)
                    t.testing.assert_close(
                        folded(data["validation"][:2, :-1], use_cache=False).logits,
                        sample,
                        atol=4e-4,
                        rtol=5e-5,
                    )
                    for i in (1, 3):
                        assert {id(p) for p in shared[i].parameters()} == {
                            id(p) for p in shared[i + 1].parameters()
                        }
                    evaluated[step] = evaluate(folded)
            results[name] = dict(evaluated[step], fit=dict(report, selected=step))

    for arm, supervised in objectives.items():
        fit_arm(arm, supervised)
    with weights.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    rec = {
        "seed": seed,
        "checkpoint": digest,
        "windows": hashes,
        "schedule": [x.tolist() for x in schedule],
        "boundaries": list(zip(STUDENT_BOUNDARIES, TEACHER_BOUNDARIES, strict=True)),
        "scales": [float(s) for s in scales],
        "teacher": test_ref.argmax(-1).flatten().tolist(),
        "actual": actual.tolist(),
        "expected": expected,
        "results": results,
    }
    if latest_boundary:
        rec["supervision"] = {
            arm: [STUDENT_BOUNDARIES[i] for i in indices]
            for arm, indices in objectives.items()
        }
    (output / f"{seed}.json").write_text(
        json.dumps(rec, separators=(",", ":")) + chr(10)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("source", "corpus", "weights", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("--fixed-step", action="store_true")
    parser.add_argument("--latest-boundary", action="store_true")
    args = parser.parse_args()
    if args.latest_boundary and not args.fixed_step:
        parser.error("--latest-boundary requires --fixed-step")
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
        args.fixed_step,
        args.latest_boundary,
    )
