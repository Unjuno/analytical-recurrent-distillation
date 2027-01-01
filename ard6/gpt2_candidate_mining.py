"""Mine low teacher-candidate recall windows at the shared GPT-2 training fork."""

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path
from time import perf_counter

import torch as t
from transformers import AutoTokenizer, GPT2LMHeadModel

from .gpt2_distill import attach_adapters, fold_adapters, windows
from .gpt2_generation_gate import generate
from .gpt2_matched_routing import load_student
from .gpt2_pilot import PROMPTS
from .gpt2_state_probes import compare
from .gpt2_update_placement import fit_budgets, generate_cases, restore


@t.no_grad()
def mine(model, teacher, tokens, candidates):
    misses = []
    for chunk in candidates.split(4):
        x = tokens[chunk, :-1]
        target = teacher(x, use_cache=False).logits.argmax(-1, keepdim=True)
        logits = model(x, use_cache=False).logits
        ranks = 1 + (logits > logits.gather(-1, target)).sum(-1)
        misses.extend((ranks > 100).sum(-1).tolist())
    # Stable sorting uses the original seeded permutation to break ties.
    order = sorted(range(len(misses)), key=lambda i: -misses[i])
    return candidates[order[:24]], misses


def focus_features(teacher_logits, student_logits):
    leaders = teacher_logits.topk(2, dim=-1)
    margin = leaders.values[..., 0] - leaders.values[..., 1]
    chosen = student_logits.gather(-1, leaders.indices[..., :1])
    rank = 1 + (student_logits > chosen).sum(-1)
    return margin, rank


def run(source, corpus, weights, output, seed, token_weighting=False):
    tok = AutoTokenizer.from_pretrained(source, local_files_only=True)
    teacher = (
        GPT2LMHeadModel.from_pretrained(
            source, local_files_only=True, attn_implementation="eager"
        )
        .eval()
        .requires_grad_(False)
    )
    data = {
        name: windows(corpus, tok, name, seed + i * 10000, count)
        for i, (name, count) in enumerate(
            (("train", 128), ("validation", 12), ("test", 24))
        )
    }
    hashes = {
        name: [hashlib.sha256(x.numpy().tobytes()).hexdigest() for x in tokens]
        for name, tokens in data.items()
    }
    assert not any(set(a) & set(b) for a, b in combinations(hashes.values(), 2))
    rng = t.Generator().manual_seed(seed)
    order = t.randperm(128, generator=rng)
    prefix, candidates = order[:24], order[24:]
    ordering = t.randperm(24, generator=rng)
    groups = dict(
        wiki=[data["test"][:, :8]],
        hand=[tok(g[0], return_tensors="pt").input_ids for g in PROMPTS],
    )
    actual = data["test"][:, 1:].flatten()
    with t.no_grad():
        common_labels = t.cat(
            [
                teacher(data["train"][i, :-1], use_cache=False).logits
                for i in prefix.split(4)
            ]
        )
        val_ref = teacher(data["validation"][:, :-1], use_cache=False).logits
        end = teacher.transformer(
            data["test"][:, :-1], use_cache=False
        ).last_hidden_state.flatten(0, 1)
        target = teacher.lm_head(end)
        expected = {
            k: [generate(teacher, p)["tokens"] for p in prompts]
            for k, prompts in groups.items()
        }
        base = load_student(source, weights).requires_grad_(False)
        hidden = base.transformer(
            data["test"][:, :-1], use_cache=False
        ).last_hidden_state.flatten(0, 1)
        baseline = compare(base.lm_head(hidden), target, actual, hidden, end)
        baseline.update(fit=None, generation=generate_cases(base, groups, expected))
    del base

    results, selection, mining_seconds = dict(baseline=baseline), None, 0.0
    for arm in ("uniform", "weighted" if token_weighting else "mined"):
        model = load_student(source, weights).requires_grad_(False)
        blocks = model.transformer.h
        t.manual_seed(seed + 5000)
        adapters = attach_adapters(blocks[1:3], True, rank=16) + attach_adapters(
            blocks[3:5], True, rank=16
        )
        params = [p for p in model.parameters() if p.requires_grad]
        indices = t.cat((prefix, candidates[:24][ordering]))
        train = data["train"][indices].clone()
        labels = val_ref.new_empty((48, *val_ref.shape[1:]))
        labels[:24].copy_(common_labels)

        def predict(part, index):
            x = train if part == "train" else data["validation"]
            return model(x[index, :-1], use_cache=False).logits

        focus = None

        def loss_weights(step, ix):
            return focus[ix - 24] if step >= 12 else None

        @t.no_grad()
        def prepare_suffix(step):
            nonlocal selection, mining_seconds, focus
            if step != 12:
                return
            start = perf_counter()
            if arm == "mined":
                chosen, miss = mine(model, teacher, data["train"], candidates)
                indices[24:] = chosen[ordering]
                train[24:] = data["train"][indices[24:]]
                selection = dict(candidates=candidates.tolist(), misses=miss)
            for lo in range(24, 48, 4):
                labels[lo : lo + 4] = teacher(
                    train[lo : lo + 4, :-1], use_cache=False
                ).logits
            if arm == "weighted":
                blocks = []
                for lo in range(24, 48, 4):
                    student_logits = predict("train", slice(lo, lo + 4))
                    blocks.append(focus_features(labels[lo : lo + 4], student_logits))
                margin = t.cat([a for a, _ in blocks])
                rank = t.cat([b for _, b in blocks])
                focus = 1.0 + 2.0 * ((margin >= 1.0) & (rank > 100))
                selection = dict(
                    teacher_margin=margin.tolist(),
                    student_rank=rank.tolist(),
                    token_weights=focus.tolist(),
                )
            if arm in ("mined", "weighted"):
                mining_seconds = perf_counter() - start

        schedule = list(t.arange(48).split(2))
        report, values = fit_budgets(
            predict,
            params,
            labels,
            val_ref,
            schedule,
            (24,),
            on_step=prepare_suffix,
            loss_weights=loss_weights if arm == "weighted" else None,
        )[24]
        report["draws"] = indices.reshape(-1, 2).tolist()
        restore(params, values)
        with t.inference_mode():
            sample = predict("validation", slice(0, 2))
            fold_adapters(adapters)
            t.testing.assert_close(
                predict("validation", slice(0, 2)), sample, atol=4e-4, rtol=5e-5
            )
            for i in (1, 3):
                assert {id(p) for p in blocks[i].parameters()} == {
                    id(p) for p in blocks[i + 1].parameters()
                }
            h = model.transformer(
                data["test"][:, :-1], use_cache=False
            ).last_hidden_state.flatten(0, 1)
            result = compare(model.lm_head(h), target, actual, h, end)
            result.update(
                fit=report, generation=generate_cases(model, groups, expected)
            )
        results[arm] = result
    with weights.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    record = dict(
        seed=seed,
        checkpoint=digest,
        windows=hashes,
        teacher=target.argmax(-1).tolist(),
        actual=actual.tolist(),
        expected=expected,
        selection=selection,
        mining_and_label_seconds=mining_seconds,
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
    parser.add_argument("--token-weighting", action="store_true")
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
        args.token_weighting,
    )
