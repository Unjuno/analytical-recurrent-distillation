"""Audit the matched GPT-2 input-dependent residual correction trials."""

import argparse
import json
from pathlib import Path
from statistics import mean

from .verify_gpt2_data import write_summary


def compare(output, control):
    rows = []
    for seed in range(2001, 2006):
        ref, new = [
            json.loads((root / f"{seed}.json").read_text())
            for root in (control, output)
        ]
        assert ref["seed"] == new["seed"] == seed
        assert ref["checkpoint"] == new["checkpoint"]
        assert ref["window_hashes"] == new["window_hashes"]
        trial = new["results"]["modulated"]
        train = trial["training"]
        shared = ref["results"]["shared"]
        assert (
            train["trainable_parameters"] == shared["training"]["trainable_parameters"]
        )
        assert (
            trial["metrics"]["weight_parameters"]
            == shared["metrics"]["weight_parameters"]
        )
        assert train["validation"][0] == shared["training"]["validation"][0]
        assert [x["step"] for x in train["validation"]] == list(range(0, 17, 4))
        assert (
            train["selected_step"]
            == min(train["validation"], key=lambda x: x["kl"])["step"]
        )
        assert len(trial["generation"]) == 5
        for sample, prev in zip(trial["generation"], shared["generation"], strict=True):
            assert sample["teacher_tokens"] == prev["teacher_tokens"]
            assert sample["cache_bytes"] == prev["cache_bytes"]
            pairs = list(zip(sample["tokens"], sample["teacher_tokens"], strict=True))
            assert len(pairs) == 6
            assert sample["prefix"] == next(
                (i for i, (a, b) in enumerate(pairs) if a != b), 6
            )
        row = dict(seed=seed)
        for name, arm in (*ref["results"].items(), ("modulated", trial)):
            for key in ("agreement", "nll", "kl"):
                row[f"{name}_{key}"] = arm["metrics"][key]
            row[f"{name}_prefix"] = mean(x["prefix"] for x in arm["generation"])
            row[f"{name}_cache_matches"] = sum(
                x["cache_matches"] for x in arm["generation"]
            )
        for key in ("agreement", "nll", "kl", "prefix"):
            row[f"delta_{key}"] = row[f"modulated_{key}"] - row[f"shared_{key}"]
        rows.append(row)
    write_summary(output, "paired", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("control", type=Path)
    args = parser.parse_args()
    compare(args.output, args.control)
