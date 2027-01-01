"""Check paired teacher-choice outcomes against the prior full-distribution control."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def verify(root, previous):
    rows = []
    for seed in range(1701, 1706):
        trial = json.loads((root / f"{seed}.json").read_text())
        control = json.loads((previous / f"{seed}.json").read_text())["results"][
            "shared"
        ]
        assert trial["seed"] == seed
        np.testing.assert_array_equal(
            trial["local"]["token_top1"], control["local"]["token_top1"]
        )
        for metric in ("agreement", "kl", "nll"):
            np.testing.assert_allclose(
                trial["local"][metric], control["local"][metric], rtol=1e-5, atol=1e-6
            )
        best = min(
            trial["training"]["validation"], key=lambda item: item["kl_temperature_2"]
        )
        assert best["step"] == trial["training"]["selected_step"]
        for record in (trial, control):
            assert len(record["generation"]) == 5
            for sample in record["generation"]:
                prefix = next(
                    (
                        i
                        for i, (a, b) in enumerate(
                            zip(sample["tokens"], sample["teacher_tokens"])
                        )
                        if a != b
                    ),
                    8,
                )
                assert prefix == sample["prefix"]
        a, b = trial["trained"], control["end_to_end"]
        row = {"seed": seed}
        for metric in ("agreement", "kl", "nll"):
            row[f"choice_{metric}"], row[f"soft_{metric}"] = a[metric], b[metric]
            row[f"delta_{metric}"] = a[metric] - b[metric]
        for name, record in (("choice", trial), ("soft", control)):
            row[f"{name}_prefix"] = np.mean([r["prefix"] for r in record["generation"]])
            row[f"{name}_cache_top1_count"] = sum(
                r["cache_agreement"] for r in record["generation"]
            )
        rows.append(row)
    with (root / "metrics.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (root / "summary.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["metric", "mean", "median", "min", "max", "lo95", "hi95"])
        for key in rows[0]:
            if key == "seed":
                continue
            values = np.array([r[key] for r in rows])
            avg = values.mean()
            half = 2.776445 * values.std(ddof=1) / np.sqrt(5)
            writer.writerow(
                [
                    key,
                    avg,
                    np.median(values),
                    values.min(),
                    values.max(),
                    avg - half,
                    avg + half,
                ]
            )


def verify_checkpoint(root, source, corpus, weights):
    import torch as t
    from transformers import AutoTokenizer, GPT2LMHeadModel
    from .gpt2_distill import windows
    from .gpt2_pilot import paired_stage

    t.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    teacher = GPT2LMHeadModel.from_pretrained(
        source, local_files_only=True, attn_implementation="eager"
    ).eval()
    trial = json.loads((root / "1701.json").read_text())
    student = paired_stage(
        teacher, True, trial.get("calls", 6), anchored=trial.get("anchored", False)
    )
    student.load_state_dict(t.load(weights, weights_only=True))
    if trial.get("anchored", False):
        for index in (0, -1):
            current = student.transformer.h[index].state_dict()
            reference = teacher.transformer.h[index].state_dict()
            for name in reference:
                t.testing.assert_close(current[name], reference[name], atol=0, rtol=0)
    test = windows(corpus, tokenizer, "test", 21701, 24)
    with t.inference_mode():
        tokens = student(test[:, :-1], use_cache=False).logits.argmax(-1).tolist()
    np.testing.assert_array_equal(tokens, trial["trained"]["token_top1"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument(
        "--checkpoint-audit", nargs=3, type=Path, metavar=("MODEL", "CORPUS", "WEIGHTS")
    )
    args = parser.parse_args()
    verify(args.root, args.previous)
    if args.checkpoint_audit:
        verify_checkpoint(args.root, *args.checkpoint_audit)
