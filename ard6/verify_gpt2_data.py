"""Verify paired data-budget trials, and optionally reload the fixed-seed models."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def write_summary(root, name, rows):
    with (root / f"{name}.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (root / f"{name}-summary.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["metric", "mean", "median", "min", "max", "lo95", "hi95"])
        for key in list(rows[0])[1:]:
            v = np.array([r[key] for r in rows])
            m = v.mean()
            half = 2.776445 * v.std(ddof=1) / np.sqrt(len(v))
            writer.writerow([key, m, np.median(v), min(v), max(v), m - half, m + half])


def compare(root, previous):
    rows = []
    for seed in range(1701, 1706):
        large = json.loads((root / f"{seed}.json").read_text())
        small = json.loads((previous / f"{seed}.json").read_text())
        assert large["seed"] == small["seed"] == seed
        assert large["train_windows"] == 128 and small.get("train_windows", 32) == 32
        assert (
            large["calls"] == small["calls"] == 6
            and large["steps"] == small["steps"] == 48
        )
        assert large["anchored"] and small["anchored"]
        row = {"seed": seed}
        for label, trial in (("small", small), ("large", large)):
            for metric in ("agreement", "nll", "kl", "weight_parameters"):
                row[f"{label}_{metric}"] = trial["trained"][metric]
            samples = trial["generation"]
            assert len(samples) == 5
            for actual, ref in zip(samples, small["generation"]):
                assert actual["teacher_tokens"] == ref["teacher_tokens"]
            row[f"{label}_prefix"] = np.mean([g["prefix"] for g in samples])
            row[f"{label}_cache_matches"] = sum(g["cache_agreement"] for g in samples)
            row[f"{label}_cache_max_error"] = max(g["cache_error"] for g in samples)
        for metric in ("agreement", "nll", "kl", "prefix"):
            row[f"delta_{metric}"] = row[f"large_{metric}"] - row[f"small_{metric}"]
        rows.append(row)
    write_summary(root, "paired", rows)


def reload_evaluate(root, previous, source, corpus, small_weights, large_weights):
    import torch as t
    from transformers import AutoTokenizer, GPT2LMHeadModel

    from .gpt2_distill import score, windows
    from .gpt2_pilot import paired_stage

    t.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    teacher = GPT2LMHeadModel.from_pretrained(
        source, local_files_only=True, attn_implementation="eager"
    ).eval()
    models = {}
    weights_hashes = {}
    for label, path in (("small", small_weights), ("large", large_weights)):
        model = paired_stage(teacher, True, 6, anchored=True)
        model.load_state_dict(t.load(path, weights_only=True))
        models[label] = model
        with path.open("rb") as stream:
            import hashlib

            weights_hashes[label] = hashlib.file_digest(stream, "sha256").hexdigest()
    existing = set()
    for seed in range(1701, 1706):
        train32 = windows(corpus, tokenizer, "train", seed, 32)
        train128 = windows(corpus, tokenizer, "train", seed, 128)
        val = windows(corpus, tokenizer, "validation", seed + 10000, 8)
        test = windows(corpus, tokenizer, "test", seed + 20000, 24)
        assert t.equal(train32, train128[:32])
        recorded = json.loads((root / f"{seed}.json").read_text())["window_hashes"]
        for name, values in (
            ("train", train128),
            ("first32", train32),
            ("validation", val),
            ("test", test),
        ):
            assert sha256(values.numpy().tobytes()).hexdigest() == recorded[name]
        sets = [{tuple(i) for i in values.tolist()} for values in (train128, val, test)]
        assert all(not sets[i] & sets[j] for i, j in ((0, 1), (0, 2), (1, 2)))
        existing.update(sets[-1])
        if seed == 1701:
            with t.no_grad():
                for label, path in (("small", previous), ("large", root)):
                    actual = (
                        models[label](test[:, :-1], use_cache=False)
                        .logits.argmax(-1)
                        .tolist()
                    )
                    expected = json.loads((path / "1701.json").read_text())["trained"][
                        "token_top1"
                    ]
                    assert actual == expected
    rows = []
    raw = []
    with t.no_grad():
        for seed in range(2701, 2706):
            chosen = []
            for ids in windows(corpus, tokenizer, "test", seed, 64).tolist():
                key = tuple(ids)
                if key in existing:
                    continue
                existing.add(key)
                chosen.append(ids)
                if len(chosen) == 24:
                    break
            assert len(chosen) == 24
            x = t.tensor(chosen)
            ref = teacher(x[:, :-1], use_cache=False).logits
            samples = {label: score(model, ref, x) for label, model in models.items()}
            row = {"seed": seed}
            for metric in ("agreement", "nll", "kl"):
                for label in models:
                    row[f"{label}_{metric}"] = samples[label][metric]
                row[f"delta_{metric}"] = row[f"large_{metric}"] - row[f"small_{metric}"]
            rows.append(row)
            raw.append(
                dict(
                    seed=seed,
                    token_hash=sha256(x.numpy().tobytes()).hexdigest(),
                    scores=samples,
                )
            )
    write_summary(root, "new-windows", rows)
    (root / "new-windows.json").write_text(
        json.dumps(
            dict(training_seed=1701, weights_hashes=weights_hashes, rows=raw), indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument(
        "--reload",
        nargs=4,
        type=Path,
        metavar=("MODEL", "CORPUS", "WEIGHTS32", "WEIGHTS128"),
    )
    args = parser.parse_args()
    compare(args.root, args.previous)
    if args.reload:
        reload_evaluate(args.root, args.previous, *args.reload)
