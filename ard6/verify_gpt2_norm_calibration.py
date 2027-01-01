"""Audit paired normalization calibration decisions and generation."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .verify_gpt2_data import write_summary


def verify(root):
    rows = []
    checkpoint = None
    for seed in range(1901, 1906):
        data = json.loads((root / f"{seed}.json").read_text())
        assert data["seed"] == seed
        checkpoint = data["checkpoint"] if checkpoint is None else checkpoint
        assert data["checkpoint"] == checkpoint
        runs = data["results"]
        assert len({r["metrics"]["weight_parameters"] for r in runs.values()}) == 1
        row = dict(seed=seed)
        for method, outcome in runs.items():
            data = outcome["calibration"]
            if method == "hidden":
                assert data["selected"] == min(
                    data["validation"], key=lambda r: (r["kl"], r["strength"])
                )
            if method == "logits":
                assert data["selected"] == min(
                    data["validation"], key=lambda r: r["kl"]
                )
            for k in ("agreement", "nll", "kl"):
                row[f"{method}_{k}"] = outcome["metrics"][k]
            gen = outcome["generation"]
            row[f"{method}_prefix"] = np.mean([r["prefix"] for r in gen])
            row[f"{method}_cache_matches"] = sum(r["cache_matches"] for r in gen)
            assert [r["teacher_tokens"] for r in gen] == [
                r["teacher_tokens"] for r in runs["base"]["generation"]
            ]
            for r in gen:
                assert r["prefix"] == next(
                    (
                        i
                        for i, (a, b) in enumerate(
                            zip(r["tokens"], r["teacher_tokens"])
                        )
                        if a != b
                    ),
                    6,
                )
        for method in ("hidden", "logits"):
            for k in ("agreement", "nll", "kl", "prefix"):
                row[f"delta_{method}_{k}"] = row[f"{method}_{k}"] - row[f"base_{k}"]
        rows.append(row)
    write_summary(root, "paired", rows)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), layout="constrained")
    for ax, key, title, scale in zip(
        axes,
        ("agreement", "kl", "prefix"),
        ("Teacher Top-1 (%)", "Teacher-to-student KL", "Matching prefix (tokens)"),
        (100, 1, 1),
    ):
        for row in rows:
            ax.plot(
                range(3),
                [
                    scale * row[f"{method}_{key}"]
                    for method in ("base", "hidden", "logits")
                ],
                "o-",
                alpha=0.7,
            )
        ax.set(
            xticks=range(3),
            xticklabels=("Base", "Hidden fit", "Logit fit"),
            title=title,
        )
        ax.grid(axis="y", alpha=0.25)
    fig.savefig(root / "paired.png", dpi=150)


def audit_windows(root, source, corpus):
    from transformers import AutoTokenizer
    from .gpt2_distill import windows

    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    rows = []
    for seed in range(1901, 1906):
        data = [
            windows(corpus, tokenizer, name, seed + 10000 * i, count)
            for i, (name, count) in enumerate(
                (("train", 32), ("validation", 8), ("test", 24))
            )
        ]
        sets = [{tuple(r) for r in x.tolist()} for x in data]
        assert all(not sets[i] & sets[j] for i, j in ((0, 1), (0, 2), (1, 2)))
        rows.append(
            dict(
                seed=seed,
                hashes={
                    k: hashlib.sha256(x.numpy().tobytes()).hexdigest()
                    for k, x in zip(("train", "validation", "test"), data)
                },
            )
        )
    (root / "window-audit.json").write_text(json.dumps(rows, indent=2) + chr(10))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--windows", nargs=2, type=Path, metavar=("SOURCE", "CORPUS"))
    args = parser.parse_args()
    verify(args.root)
    if args.windows:
        audit_windows(args.root, *args.windows)
