"""Audit matched GPT-2 final-block calibration and the frozen prefix."""

import argparse
import hashlib
import json
from pathlib import Path

from .verify_gpt2_data import write_summary


def verify(root, prior):
    rows = []
    windows = {
        v["seed"]: v["hashes"]
        for v in json.loads((prior / "window-audit.json").read_text())
    }
    for seed in range(1901, 1906):
        current = json.loads((root / f"{seed}.json").read_text())
        previous = json.loads((prior / f"{seed}.json").read_text())
        assert current["seed"] == previous["seed"] == seed
        assert current["checkpoint"] == previous["checkpoint"]
        assert current["window_hashes"] == windows[seed]
        assert (
            current["training"]["selected_step"]
            == min(current["training"]["validation"], key=lambda r: r["kl"])["step"]
        )
        reference = previous["results"]["logits"]
        row = dict(seed=seed)
        for label, value in (("norm", reference), ("block", current)):
            for k in ("agreement", "nll", "kl", "weight_parameters"):
                row[f"{label}_{k}"] = value["metrics"][k]
            samples = value["generation"]
            for a, b in zip(samples, reference["generation"], strict=True):
                assert a["teacher_tokens"] == b["teacher_tokens"]
                assert a["prefix"] == next(
                    (
                        i
                        for i, (x, y) in enumerate(
                            zip(a["tokens"], a["teacher_tokens"])
                        )
                        if x != y
                    ),
                    6,
                )
            row[f"{label}_prefix"] = sum(r["prefix"] for r in samples) / len(samples)
            row[f"{label}_cache_matches"] = sum(r["cache_matches"] for r in samples)
        assert row["norm_weight_parameters"] == row["block_weight_parameters"]
        for k in ("agreement", "nll", "kl", "prefix"):
            row[f"delta_{k}"] = row[f"block_{k}"] - row[f"norm_{k}"]
        rows.append(row)
    write_summary(root, "paired", rows)


def audit_checkpoint(root, base_path, final_path):
    import torch as t

    base = t.load(base_path, weights_only=True)
    tuned = t.load(final_path, weights_only=True)
    assert base.keys() == tuned.keys()
    changed = {k for k in base if not t.equal(base[k], tuned[k])}
    allowed = {
        "transformer.ln_f.weight",
        "transformer.ln_f.bias",
        *(
            f"transformer.h.5.{name}.weight"
            for name in ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj")
        ),
    }
    assert changed <= allowed
    with final_path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    (root / "checkpoint-audit.json").write_text(
        json.dumps(
            dict(
                seed=1901,
                checkpoint_sha256=digest,
                changed_keys=sorted(changed),
                total_keys=len(base),
            ),
            indent=2,
        )
        + chr(10)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument(
        "--audit-checkpoint", nargs=2, type=Path, metavar=("BASE", "FOLDED")
    )
    args = parser.parse_args()
    verify(args.root, args.prior)
    if args.audit_checkpoint:
        audit_checkpoint(args.root, *args.audit_checkpoint)
