"""Offline GPT-2 suffix intervention on teacher-forced context."""

import argparse
import hashlib
import json
from pathlib import Path

import torch as t
from transformers import AutoTokenizer, GPT2LMHeadModel

from .gpt2_distill import windows
from .gpt2_matched_routing import load_student


def suffix_hidden(student, states):
    length = states.size(1)
    future = t.ones((length, length), dtype=t.bool).triu(1)
    mask = t.zeros((length, length), dtype=states.dtype).masked_fill(
        future, t.finfo(states.dtype).min
    )
    block = student.transformer.h[-1](
        states, attention_mask=mask[None, None], use_cache=False
    )
    hidden = block[0] if isinstance(block, tuple) else block
    return student.transformer.ln_f(hidden)


def suffix(student, states):
    return student.lm_head(suffix_hidden(student, states))


def run(source, corpus, weights, output, seed):
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    teacher = (
        GPT2LMHeadModel.from_pretrained(
            source, local_files_only=True, attn_implementation="eager"
        )
        .eval()
        .requires_grad_(False)
    )
    student = load_student(source, weights).requires_grad_(False)
    rows = windows(corpus, tokenizer, "test", seed + 20000, 24)
    hashes = [hashlib.sha256(row.numpy().tobytes()).hexdigest() for row in rows]

    decisions = []
    for batch in rows.split(4):
        with t.no_grad():
            target = teacher(batch[:, :-1], output_hidden_states=True, use_cache=False)
            start = student(batch[:, :-1], output_hidden_states=True, use_cache=False)
            teacher_states = target.hidden_states[11]
            student_states = start.hidden_states[5]
            winner = target.logits[:, -1].argmax(-1)
            student_top = start.logits[:, -1].topk(2).indices
            rival = t.where(
                student_top[:, 0] == winner, student_top[:, 1], student_top[:, 0]
            )
            rivals = t.stack((winner, rival), dim=-1)

        def margin(logits, rivals=rivals):
            pair = logits[:, -1].gather(-1, rivals)
            return pair[:, 0] - pair[:, 1]

        point = student_states.detach().requires_grad_(True)
        replay = suffix(student, point)
        t.testing.assert_close(replay, start.logits, atol=4e-4, rtol=5e-5)
        gradient = t.autograd.grad(margin(replay).sum(), point)[0]
        with t.no_grad():
            delta = teacher_states - student_states
            unit = gradient / gradient.flatten(1).norm(dim=1)[:, None, None]
            coefficient = (unit * delta).sum(dim=(1, 2))
            parallel = coefficient[:, None, None] * unit
            orthogonal = delta - parallel
            norm = orthogonal.flatten(1).norm(dim=1)
            assert (norm > 0).all()
            control = orthogonal * (coefficient.abs() / norm)[:, None, None]
            t.testing.assert_close(
                parallel.flatten(1).norm(dim=1), control.flatten(1).norm(dim=1)
            )
            # Both interventions remove the same squared distance to the target.
            control_scale = (
                norm - (norm.square() - coefficient.square()).clamp_min(0).sqrt()
            ) / norm
            matched_error = control_scale[:, None, None] * orthogonal
            matched = coefficient.abs() <= norm
            t.testing.assert_close(
                (delta - parallel)[matched].flatten(1).square().sum(dim=1),
                (delta - matched_error)[matched].flatten(1).square().sum(dim=1),
            )
            metrics = {
                "linear_margin_change": (gradient * delta).sum(dim=(1, 2)),
                "state_mse": delta.square().mean(dim=(1, 2)),
                "parallel_fraction": coefficient.square()
                / delta.flatten(1).square().sum(dim=1),
                "matched_error_eligible": matched,
            }
            for name, logits in (
                ("teacher", target.logits),
                ("baseline", start.logits),
                ("swap", suffix(student, teacher_states)),
                ("parallel", suffix(student, student_states + parallel)),
                ("equal_norm", suffix(student, student_states + control)),
                ("equal_error", suffix(student, student_states + matched_error)),
            ):
                metrics[f"{name}_margin"] = margin(logits)
                metrics[f"{name}_winner"] = logits[:, -1].argmax(-1)
            decisions.extend(
                dict(zip(metrics, row, strict=True))
                for row in zip(
                    *(values.tolist() for values in metrics.values()), strict=True
                )
            )
    with weights.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    path = output / f"{seed}.json"
    with path.open("x") as stream:
        json.dump(
            {
                "seed": seed,
                "checkpoint": digest,
                "hashes": hashes,
                "decisions": decisions,
            },
            stream,
            allow_nan=False,
        )
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("source", "corpus", "weights", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    t.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    run(args.source, args.corpus, args.weights, args.output, args.seed)
