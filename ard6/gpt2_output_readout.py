"""Compare equal-budget hidden and logit supervision of a GPT-2 residual."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch as t
from torch.nn import functional as F

from .gpt2_generation_gate import generate, prefixes
from .gpt2_pilot import PROMPTS
from .gpt2_residual_readout import attach
from .gpt2_state_probes import collect, compare, probe


def winner_hinge(logits, teacher_ids, *, per_token=False):
    """Unit margin between the teacher winner and its strongest competitor."""
    leading = logits.topk(2, dim=-1)
    is_winner = leading.indices[:, 0] == teacher_ids
    rival = t.where(is_winner, leading.values[:, 1], leading.values[:, 0])
    winner = logits.gather(-1, teacher_ids[:, None]).squeeze(-1)
    penalties = F.relu(1.0 + rival - winner)
    return penalties if per_token else penalties.mean()


def fit_trajectory(train, target, val, val_target, head, initial, objective, seed, lr):
    w, b = [t.nn.Parameter(x.clone()) for x in initial]
    opt = t.optim.AdamW((w, b), lr=lr, weight_decay=0.0)
    rng = t.Generator().manual_seed(seed)
    with t.no_grad():
        val_logits = F.linear(val_target, head)
        labels = val_logits.argmax(-1)
        probabilities = val_logits.softmax(-1)
    trace, candidates = [], {}
    for step in range(13):
        if step % 3 == 0:
            with t.no_grad():
                logits = F.linear(val + (val @ w + b), head)
                kl = float(
                    F.kl_div(
                        logits.log_softmax(-1), probabilities, reduction="batchmean"
                    )
                )
                agreement = int((logits.argmax(-1) == labels).sum())
            trace.append(dict(step=step, agreement=agreement, kl=kl))
            candidates[step] = (w.detach().clone(), b.detach().clone())
        if step < 12:
            idx = t.randint(len(train), (32,), generator=rng)
            x = train[idx]
            y = target[idx]
            hidden = x + (x @ w + b)
            if objective in ("output", "ranked"):
                logits = F.linear(hidden, head)
                teacher_logits = F.linear(y, head)
                loss = F.cross_entropy(logits, teacher_logits.softmax(-1))
                if objective == "ranked":
                    loss = loss + 0.25 * winner_hinge(logits, teacher_logits.argmax(-1))
            else:
                loss = F.mse_loss(hidden, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return candidates, trace


def select_checkpoint(candidates, trace, require_kl=False):
    eligible = (r for r in trace if not require_kl or r["kl"] <= trace[0]["kl"])
    best = max(eligible, key=lambda r: (r["agreement"], -r["kl"], -r["step"]))
    w, b = candidates[best["step"]]
    return w, b, dict(selected=best["step"], validation=trace)


def fit(train, target, val, val_target, head, initial, objective, seed):
    candidates, trace = fit_trajectory(
        train, target, val, val_target, head, initial, objective, seed, 0.0003
    )
    return select_checkpoint(candidates, trace)


def run(source, corpus, weights, output, seed):
    tok, teacher, model, data, hashes, states, targets = collect(
        source, corpus, weights, seed
    )
    train, val, test = (x["final"].clone() for x in states)
    targets = [x.clone() for x in targets]
    head = model.lm_head.weight.detach().clone()
    with t.no_grad():
        w, b, ridge = probe(train, targets[0] - train, val, targets[1] - val)
    fits = {"ridge": (w, b, None, 0.0)}
    for objective in ("hidden", "output"):
        start = perf_counter()
        fw, fb, history = fit(
            train, targets[0], val, targets[1], head, (w, b), objective, seed
        )
        fits[objective] = (fw, fb, history, perf_counter() - start)
    with t.inference_mode():
        actual = data[2][:, 1:].flatten()
        reference = F.linear(targets[2], head)
        groups = dict(
            wiki=[data[2][:, :8]],
            hand=[tok(group[0], return_tensors="pt").input_ids for group in PROMPTS],
        )
        expected = {
            name: [generate(teacher, p)["tokens"] for p in batch]
            for name, batch in groups.items()
        }
        results = {}
        for arm, (fw, fb, history, seconds) in fits.items():
            hidden = test + (test @ fw + fb)
            row = compare(F.linear(hidden, head), reference, actual, hidden, targets[2])
            row.update(fit=history, fit_seconds=seconds)
            with attach(model, "final", fw, fb, 1.0):
                sample = model(data[2][:2, :-1], use_cache=False).logits.flatten(0, 1)
                t.testing.assert_close(
                    sample, F.linear(hidden[:32], head), atol=4e-4, rtol=5e-5
                )
                selected = {}
                for name, prompts in groups.items():
                    cases = []
                    for prompt, teacher_tokens in zip(
                        prompts, expected[name], strict=True
                    ):
                        case = generate(model, prompt, audit=True)
                        case["prefixes"] = prefixes(case["tokens"], teacher_tokens)
                        cases.append(case)
                    selected[name] = cases
                row["generation"] = selected
            results[arm] = row
    with weights.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    record = dict(
        seed=seed,
        checkpoint=digest,
        windows=hashes,
        ridge=ridge,
        teacher=reference.argmax(-1).tolist(),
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
