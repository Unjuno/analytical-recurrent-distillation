"""Compare final-block fits on matched corpus and rollout training windows."""

import argparse
import json
from pathlib import Path
from statistics import mean

from .verify_gpt2_data import write_summary


def compare(output, control):
    rows = []
    for seed in range(1901, 1906):
        corpus, rollout = [
            json.loads((root / f"{seed}.json").read_text())
            for root in (control, output)
        ]
        assert rollout["seed"] == corpus["seed"] == seed
        assert rollout["checkpoint"] == corpus["checkpoint"]
        assert rollout["window_hashes"] == corpus["window_hashes"]
        assert rollout["training"]["changed_input_tokens"] > 0
        assert (
            rollout["training"]["rollout_train_hash"]
            != corpus["window_hashes"]["train"]
        )
        for actual, expected in zip(
            rollout["generation"], corpus["generation"], strict=True
        ):
            assert actual["teacher_tokens"] == expected["teacher_tokens"]
        assert (
            rollout["training"]["validation"][0] == corpus["training"]["validation"][0]
        )
        row = dict(
            seed=seed, changed_input_tokens=rollout["training"]["changed_input_tokens"]
        )
        for name, trial in (("corpus", corpus), ("rollout", rollout)):
            training = trial["training"]
            assert [x["step"] for x in training["validation"]] == list(range(0, 33, 4))
            assert (
                training["selected_step"]
                == min(training["validation"], key=lambda x: x["kl"])["step"]
            )
            assert (
                training["trainable_parameters"]
                == corpus["training"]["trainable_parameters"]
            )
            assert (
                trial["metrics"]["weight_parameters"]
                == corpus["metrics"]["weight_parameters"]
            )
            for key in ("agreement", "nll", "kl"):
                row[f"{name}_{key}"] = trial["metrics"][key]
            samples = trial["generation"]
            assert len(samples) == 5
            for sample in samples:
                pairs = list(
                    zip(sample["tokens"], sample["teacher_tokens"], strict=True)
                )
                assert len(pairs) == 6
                assert sample["prefix"] == next(
                    (i for i, (a, b) in enumerate(pairs) if a != b), 6
                )
            row[f"{name}_prefix"] = mean(x["prefix"] for x in samples)
            row[f"{name}_first_token_match"] = mean(x["prefix"] >= 1 for x in samples)
            row[f"{name}_cache_matches"] = sum(x["cache_matches"] for x in samples)
        for key in ("agreement", "nll", "kl", "prefix", "first_token_match"):
            row[f"delta_{key}"] = row[f"rollout_{key}"] - row[f"corpus_{key}"]
        rows.append(row)
    write_summary(output, "paired", rows)
    return rows


def plot(output, rows):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.4), layout="constrained")
    panels = (
        ("agreement", "Corpus teacher Top-1 (%)", 100),
        ("prefix", "Mean matching greedy prefix (tokens)", 1),
    )
    for axis, (key, label, scale) in zip(axes, panels, strict=True):
        for row in rows:
            axis.plot(
                [0, 1],
                [scale * row[f"{arm}_{key}"] for arm in ("corpus", "rollout")],
                "o-",
                alpha=0.75,
            )
        axis.set(
            xticks=[0, 1], xticklabels=["Corpus", "Student histories"], ylabel=label
        )
        axis.grid(axis="y", alpha=0.25)
    fig.savefig(output / "paired.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("control", type=Path)
    args = parser.parse_args()
    plot(args.output, compare(args.output, args.control))
