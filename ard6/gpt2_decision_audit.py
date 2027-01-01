"""Measure ranks and logit gaps on held-out GPT-2 token decisions."""

import argparse
import hashlib
import json
from pathlib import Path

import torch as t
from transformers import AutoTokenizer, GPT2LMHeadModel

from .gpt2_distill import windows
from .gpt2_pilot import paired_stage
from .gpt2_step_bias import add_biases


def decision_metrics(teacher, student):
    teacher_top = teacher.topk(2)
    target = teacher_top.indices[..., :1]
    student_top = student.max(dim=-1, keepdim=True)
    target_score = student.gather(-1, target)
    rank = 1 + (student > target_score).sum(-1)
    delta = student - teacher
    # Shift both logit vectors freely without changing their decisions.
    centered_bound = (delta.amax(-1) - delta.amin(-1)) / 2
    margin = teacher_top.values[..., 0] - teacher_top.values[..., 1]
    return dict(
        teacher_id=target.squeeze(-1),
        student_id=student_top.indices.squeeze(-1),
        teacher_margin=margin,
        student_target_rank=rank,
        student_target_ties=(student == target_score).sum(-1),
        student_gap=(student_top.values - target_score).squeeze(-1),
        centered_linf=centered_bound,
    )


@t.inference_mode()
def run(source, corpus, weights, controls, output, seed):
    tok = AutoTokenizer.from_pretrained(source, local_files_only=True)
    teacher = GPT2LMHeadModel.from_pretrained(
        source, local_files_only=True, attn_implementation="eager"
    ).eval()
    with weights.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    fit_file = controls / f"{seed - 100}.json"
    fit_bytes = fit_file.read_bytes()
    fit = json.loads(fit_bytes)
    assert fit["checkpoint"] == digest
    student = paired_stage(teacher, True, 6, anchored=True)
    student.load_state_dict(t.load(weights, weights_only=True))
    modulated = paired_stage(teacher, True, 6, anchored=True)
    modulated.load_state_dict(student.state_dict())
    bias = add_biases(modulated, alternating=False, input_dependent=True)
    bias.copy_(t.tensor(fit["results"]["modulated"]["training"]["bias"]))
    tokens = windows(corpus, tok, "test", seed + 20000, 24)
    window_hashes = [
        hashlib.sha256(row.numpy().tobytes()).hexdigest() for row in tokens
    ]
    rows = []
    for index, batch in enumerate(tokens.split(4)):
        inputs = batch[:, :-1]
        reference = teacher(inputs, use_cache=False).logits
        for name, model in (("baseline", student), ("modulated", modulated)):
            actual = model(inputs, use_cache=False).logits
            metrics = decision_metrics(reference, actual)
            labels = tuple(metrics)
            for j, values in enumerate(
                zip(*(m.flatten().tolist() for m in metrics.values()), strict=True)
            ):
                row = dict(model=name, window=index * 4 + j // 16, position=j % 16)
                row.update(zip(labels, values, strict=True))
                rows.append(row)
    result = dict(
        seed=seed,
        checkpoint=digest,
        fitted_seed=fit["seed"],
        fit_sha256=hashlib.sha256(fit_bytes).hexdigest(),
        window_hashes=window_hashes,
        decisions=rows,
    )
    (output / f"{seed}.json").write_text(
        json.dumps(result, separators=(",", ":")) + chr(10)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("source", "corpus", "weights", "controls", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    t.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / f"{args.seed}.json").exists():
        parser.error("seed already recorded")
    run(args.source, args.corpus, args.weights, args.controls, args.output, args.seed)
