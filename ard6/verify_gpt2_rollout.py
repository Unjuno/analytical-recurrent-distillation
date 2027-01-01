"""Audit paired outcomes and isolate teacher agreement after generated suffixes."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def teacher_targets(source, corpus, weights):
    import torch as t
    from transformers import AutoTokenizer, GPT2LMHeadModel
    from .gpt2_distill import score, windows
    from .gpt2_pilot import paired_stage
    from .gpt2_rollout import rollouts

    t.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    teacher = GPT2LMHeadModel.from_pretrained(
        source, local_files_only=True, attn_implementation="eager"
    ).eval()
    model = paired_stage(teacher, True, 6, anchored=True)
    model.load_state_dict(t.load(weights, weights_only=True))
    test = windows(corpus, tokenizer, "test", 21701, 24)
    with t.inference_mode():
        generated = rollouts(model, test)
        targets = {"baseline": {}}
        for name, tokens in (("corpus", test), ("rollout", generated)):
            logits = teacher(tokens[:, :-1], use_cache=False).logits
            targets[name] = logits.argmax(-1).numpy()
            targets["baseline"][name] = score(model, logits, tokens)
    targets["hash"] = hashlib.sha256(generated.numpy().tobytes()).hexdigest()
    return targets


def verify(root, targets):
    if targets is not None:
        (root / "starting-checkpoint.json").write_text(
            json.dumps(targets["baseline"], indent=2) + "\n"
        )
    rows = []
    reference = None
    for seed in range(1801, 1806):
        trial = json.loads((root / f"{seed}.json").read_text())
        assert trial["seed"] == seed
        signature = tuple(
            trial[k]
            for k in ("checkpoint_sha256", "train_rollout_hash", "test_rollout_hash")
        )
        reference = signature if reference is None else reference
        assert signature == reference
        if targets is not None:
            assert targets["hash"] == trial["test_rollout_hash"]
        row = dict(seed=seed)
        for name, result in trial["results"].items():
            assert (
                result["training"]["selected_step"]
                == min(
                    result["training"]["validation"],
                    key=lambda r: r["kl_temperature_2"],
                )["step"]
            )
            for domain in ("corpus", "rollout"):
                stats = result[domain]
                for metric in ("agreement", "nll", "kl"):
                    row[f"{name}_{domain}_{metric}"] = stats[metric]
                if targets is not None:
                    hit = np.array(stats["token_top1"]) == targets[domain]
                    np.testing.assert_allclose(
                        hit.mean(), stats["agreement"], atol=1e-7
                    )
                    row[f"{name}_{domain}_suffix_agreement"] = hit[:, 9:].mean()
            for sample in result["generation"]:
                expected = next(
                    (
                        i
                        for i, (a, b) in enumerate(
                            zip(sample["tokens"], sample["teacher_tokens"])
                        )
                        if a != b
                    ),
                    8,
                )
                assert sample["prefix"] == expected
            row[f"{name}_prefix"] = np.mean([x["prefix"] for x in result["generation"]])
            row[f"{name}_cache_matches"] = sum(
                x["cache_agreement"] for x in result["generation"]
            )
        for key in tuple(row):
            if key.startswith("rollout_"):
                entity = key.removeprefix("rollout_")
                row[f"delta_{entity}"] = row[key] - row[f"corpus_{entity}"]
        rows.append(row)
    with (root / "metrics.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (root / "summary.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["metric", "mean", "median", "min", "max", "lo95", "hi95"])
        for key in list(rows[0])[1:]:
            values = np.array([r[key] for r in rows])
            mean = values.mean()
            half = 2.776445 * values.std(ddof=1) / np.sqrt(5)
            writer.writerow(
                [
                    key,
                    mean,
                    np.median(values),
                    min(values),
                    max(values),
                    mean - half,
                    mean + half,
                ]
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--suffix-audit", nargs=3, type=Path, metavar=("SOURCE", "CORPUS", "WEIGHTS")
    )
    args = parser.parse_args()
    verify(
        args.root, teacher_targets(*args.suffix_audit) if args.suffix_audit else None
    )
