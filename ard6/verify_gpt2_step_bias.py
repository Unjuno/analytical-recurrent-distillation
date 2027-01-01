"""Audit matched GPT-2 bias-only fits and summarize paired differences."""

import argparse
import hashlib
from itertools import combinations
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
    return rows


def plot(root, rows):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), layout="constrained")
    for axis, (metric, ylabel, scale) in zip(
        axes,
        (
            ("agreement", "Teacher Top-1 (%)", 100),
            ("prefix", "Mean matching greedy prefix (tokens)", 1),
        ),
        strict=True,
    ):
        for row in rows:
            values = [
                scale * row[f"{arm}_{metric}"]
                for arm in ("baseline", "shared", "alternating")
            ]
            axis.plot([0, 1, 2], values, "o-", alpha=0.75)
        axis.set(
            xticks=[0, 1, 2],
            xticklabels=["Baseline", "Repeated", "Alternating"],
            ylabel=ylabel,
        )
        axis.grid(axis="y", alpha=0.25)
    fig.savefig(root / "paired.png", dpi=160)
    plt.close(fig)


def audit_windows(root, source, corpus):
    from transformers import AutoTokenizer

    from .gpt2_distill import windows

    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    audit = []
    for seed in range(2001, 2006):
        rec = json.loads((root / f"{seed}.json").read_text())
        hashes, sets = {}, {}
        for index, (name, split, count) in enumerate(
            (("train", "train", 32), ("val", "validation", 8), ("test", "test", 24))
        ):
            data = windows(corpus, tokenizer, split, seed + index * 10000, count)
            hashes[name] = hashlib.sha256(data.numpy().tobytes()).hexdigest()
            sets[name] = {tuple(row) for row in data.tolist()}
        assert rec["window_hashes"] == hashes
        overlaps = {
            f"{a}_{b}": len(sets[a] & sets[b]) for a, b in combinations(sets, 2)
        }
        assert not any(overlaps.values())
        audit.append(
            dict(seed=seed, hashes=hashes, exact_cross_partition_duplicates=overlaps)
        )
    (root / "window-audit.json").write_text(json.dumps(audit, indent=2) + chr(10))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--audit-windows", nargs=2, type=Path, metavar=("SOURCE", "CORPUS")
    )
    args = parser.parse_args()
    plot(args.root, verify(args.root))
    if args.audit_windows:
        audit_windows(args.root, *args.audit_windows)
