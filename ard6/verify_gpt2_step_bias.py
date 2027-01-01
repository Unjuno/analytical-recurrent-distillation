"""Audit matched GPT-2 bias-only fits and summarize paired differences."""

import argparse
import json
from pathlib import Path
from statistics import mean

from .verify_gpt2_data import write_summary


def verify(root):
    rows = []
    digest = None
    for seed in range(2001, 2006):
        record = json.loads((root / f"{seed}.json").read_text())
        assert record["seed"] == seed
        digest = digest or record["checkpoint"]
        assert record["checkpoint"] == digest
        assert len(set(record["window_hashes"].values())) == 3
        trials = record["results"]
        assert trials["baseline"]["training"] is None
        assert (
            trials["shared"]["training"]["validation"][0]
            == trials["alternating"]["training"]["validation"][0]
        )
        row = dict(seed=seed)
        for name, result in trials.items():
            training = result["training"]
            params = 0 if training is None else training["trainable_parameters"]
            if training is not None:
                assert params == 1536
                trace = training["validation"]
                assert [v["step"] for v in trace] == list(range(0, 17, 4))
                assert (
                    min(trace, key=lambda v: v["kl"])["step"]
                    == training["selected_step"]
                )
            assert (
                result["metrics"]["weight_parameters"]
                == trials["baseline"]["metrics"]["weight_parameters"] + params
            )
            for key in ("agreement", "nll", "kl"):
                row[f"{name}_{key}"] = result["metrics"][key]
            samples = result["generation"]
            assert len(samples) == 5
            for sample, ref in zip(
                samples, trials["baseline"]["generation"], strict=True
            ):
                assert sample["teacher_tokens"] == ref["teacher_tokens"]
                pairs = list(
                    zip(sample["tokens"], sample["teacher_tokens"], strict=True)
                )
                assert len(pairs) == 6
                assert sample["prefix"] == next(
                    (i for i, (a, b) in enumerate(pairs) if a != b), 6
                )
                assert sample["cache_bytes"] == ref["cache_bytes"]
            row[f"{name}_prefix"] = mean(s["prefix"] for s in samples)
            row[f"{name}_cache_matches"] = sum(s["cache_matches"] for s in samples)
        for key in ("agreement", "nll", "kl", "prefix"):
            row[f"delta_{key}"] = row[f"alternating_{key}"] - row[f"shared_{key}"]
        rows.append(row)
    write_summary(root, "paired", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    verify(parser.parse_args().root)
