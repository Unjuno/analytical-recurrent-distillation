"""Inspect the spectrum of folded matrix changes from paired initialization."""

import argparse
import csv
from pathlib import Path

import torch as t
from transformers import GPT2LMHeadModel

from .gpt2_pilot import paired_stage


@t.inference_mode()
def audit(source, paths, output):
    teacher = GPT2LMHeadModel.from_pretrained(
        source, local_files_only=True, attn_implementation="eager"
    ).eval()
    template = paired_stage(teacher, True, 6, anchored=True)
    keys = [
        f"transformer.h.{stage}.{key}.weight"
        for stage in (1, 3)
        for key in ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj")
    ]
    base = {key: template.state_dict()[key].double() for key in keys}
    del template, teacher
    rows = []
    for rank, path in zip((16, 64), paths, strict=True):
        state = t.load(path, weights_only=True)
        for key in keys:
            delta = state[key].double() - base[key]
            singular = t.linalg.svdvals(delta)
            energy = singular.square()
            total = energy.sum()
            assert total > 0
            rows.append(
                dict(
                    rank=rank,
                    matrix=key,
                    frobenius=total.sqrt().item(),
                    stable_rank=(total / energy[0]).item(),
                    directions_90=int(t.searchsorted(energy.cumsum(0) / total, 0.9))
                    + 1,
                    energy_after_16=(energy[16:].sum() / total).item(),
                    energy_after_32=(energy[32:].sum() / total).item(),
                )
            )
        del state
    with output.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("rank16", type=Path)
    parser.add_argument("rank64", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    t.set_num_threads(1)
    audit(args.source, (args.rank16, args.rank64), args.output)
