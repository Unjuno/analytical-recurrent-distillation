"""Compare symmetric and asymmetric six-call GPT-2 allocations."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .verify_gpt2_data import write_summary


def compare(root, control, call_allocation=False, rank_study=False):
    rows = []
    for seed in range(1701, 1706):
        a = json.loads((root / f"{seed}.json").read_text())
        b = json.loads((control / f"{seed}.json").read_text())
        assert a["seed"] == b["seed"] == seed
        assert a["calls"] == b["calls"] == 6 and a["steps"] == b["steps"] == 48
        assert a["anchored"] and b["anchored"]
        if rank_study:
            assert a["adapter_rank"] == 64 and b.get("adapter_rank", 16) == 16
            assert a["early_span"] == b.get("early_span", 5) == 5
            assert a["teacher_boundaries"] == [1, 4, 6, 9, 11]
        elif call_allocation:
            assert a["allocation"] == [3, 1] and a["early_span"] == 5
            assert a["teacher_boundaries"] == [1, 3, 4, 6, 11]
        else:
            assert a["early_span"] == 4
            assert a["teacher_boundaries"] == [1, 3, 5, 8, 11]
        row = {"seed": seed}
        for name, trial in (("sym", b), ("asym", a)):
            for k in ("agreement", "nll", "kl", "weight_parameters"):
                row[f"{name}_{k}"] = trial["trained"][k]
            samples = trial["generation"]
            row[f"{name}_prefix"] = np.mean([r["prefix"] for r in samples])
            row[f"{name}_cache_matches"] = sum(r["cache_agreement"] for r in samples)
            for g, ref in zip(samples, b["generation"], strict=True):
                assert g["teacher_tokens"] == ref["teacher_tokens"]
                assert g["prefix"] == next(
                    (
                        i
                        for i, (x, y) in enumerate(
                            zip(g["tokens"], g["teacher_tokens"])
                        )
                        if x != y
                    ),
                    8,
                )
        for k in ("agreement", "nll", "kl", "prefix"):
            row[f"delta_{k}"] = row[f"asym_{k}"] - row[f"sym_{k}"]
        rows.append(row)
    write_summary(root, "paired", rows)


def reload(root, control, source, corpus, sym, asym):
    import torch as t
    from torch.nn import functional as F
    from transformers import AutoTokenizer, GPT2LMHeadModel

    from .gpt2_distill import windows
    from .gpt2_pilot import paired_stage

    t.set_num_threads(1)
    tok = AutoTokenizer.from_pretrained(source, local_files_only=True)
    teacher = GPT2LMHeadModel.from_pretrained(
        source, local_files_only=True, attn_implementation="eager"
    ).eval()
    models = {}
    hashes = {}
    for label, weight, path in (("sym", sym, control), ("asym", asym, root)):
        record = json.loads((path / "1701.json").read_text())
        allocation = record.get("allocation")
        model = paired_stage(
            teacher,
            True,
            6,
            anchored=True,
            early_span=record.get("early_span", 5),
            allocation=tuple(allocation) if allocation else None,
        )
        model.load_state_dict(t.load(weight, weights_only=True))
        for j in (0, -1):
            restored = model.transformer.h[j].state_dict()
            for name, value in teacher.transformer.h[j].state_dict().items():
                t.testing.assert_close(restored[name], value, atol=0, rtol=0)
        models[label] = model
        with weight.open("rb") as stream:
            hashes[label] = hashlib.file_digest(stream, "sha256").hexdigest()
    seen = set()
    for seed in range(1701, 1706):
        trial = json.loads((root / f"{seed}.json").read_text())
        for j, (split, count) in enumerate(
            (("train", 32), ("validation", 8), ("test", 24))
        ):
            tokens = windows(corpus, tok, split, seed + j * 10000, count)
            assert (
                hashlib.sha256(tokens.numpy().tobytes()).hexdigest()
                == trial["window_hashes"][split]
            )
        seen.update(tuple(r) for r in tokens.tolist())
        if seed == 1701:
            with t.inference_mode():
                for label, path in (("sym", control), ("asym", root)):
                    ref = json.loads((path / "1701.json").read_text())
                    pred = models[label](tokens[:, :-1], use_cache=False).logits.argmax(
                        -1
                    )
                    np.testing.assert_array_equal(
                        pred.numpy(), ref["trained"]["token_top1"]
                    )
    rows = []
    with t.inference_mode():
        for seed in range(3001, 3006):
            chosen = []
            for ids in windows(corpus, tok, "test", seed, 64).tolist():
                key = tuple(ids)
                if key not in seen:
                    seen.add(key)
                    chosen.append(ids)
                if len(chosen) == 24:
                    break
            assert len(chosen) == 24
            x = t.tensor(chosen)
            ref = teacher(x[:, :-1], use_cache=False, output_hidden_states=True)
            row = dict(seed=seed)
            for label, model in models.items():
                got = model(x[:, :-1], use_cache=False, output_hidden_states=True)
                a, b = got.hidden_states[-1], ref.hidden_states[-1]
                row[f"{label}_agreement"] = (
                    (got.logits.argmax(-1) == ref.logits.argmax(-1))
                    .float()
                    .mean()
                    .item()
                )
                row[f"{label}_nll"] = F.cross_entropy(
                    got.logits.flatten(0, 1), x[:, 1:].flatten()
                ).item()
                row[f"{label}_kl"] = (
                    F.kl_div(
                        got.logits.log_softmax(-1),
                        ref.logits.softmax(-1),
                        reduction="batchmean",
                    ).item()
                    / 16
                )
                row[f"{label}_state_mse"] = (
                    (a - b).square().mean() / b.square().mean().clamp_min(1e-8)
                ).item()
            for k in ("agreement", "nll", "kl", "state_mse"):
                row[f"delta_{k}"] = row[f"asym_{k}"] - row[f"sym_{k}"]
            rows.append(row)
    (root / "reload-provenance.json").write_text(
        json.dumps(dict(training_seed=1701, checkpoint_sha256=hashes), indent=2) + "\n"
    )
    write_summary(root, "fresh-windows", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument(
        "--reload",
        nargs=4,
        type=Path,
        metavar=("SOURCE", "CORPUS", "SYMMETRIC", "ASYMMETRIC"),
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--call-allocation", action="store_true")
    mode.add_argument("--rank-study", action="store_true")
    args = parser.parse_args()
    compare(
        args.root,
        args.control,
        call_allocation=args.call_allocation,
        rank_study=args.rank_study,
    )
    if args.reload:
        reload(args.root, args.control, *args.reload)
