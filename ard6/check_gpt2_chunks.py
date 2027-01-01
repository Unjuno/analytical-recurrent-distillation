"""Audit folded GPT-2 prefill and multi-token cache append at longer lengths."""

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
import torch as t
from transformers import AutoTokenizer, GPT2LMHeadModel

from .gpt2_pilot import cache_size, paired_stage


def windows(corpus, tokenizer, total, seed):
    texts = pq.read_table(corpus / "test.parquet", columns=["text"])["text"].to_pylist()
    generator = t.Generator().manual_seed(seed)
    outputs = []
    for index in t.randperm(len(texts), generator=generator).tolist():
        text = texts[index].strip()
        if text.startswith("=") or len(text) < total:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) >= total:
            start = int(t.randint(len(ids) - total + 1, (), generator=generator))
            outputs.append(ids[start : start + total])
        if len(outputs) == 4:
            return t.tensor(outputs)
    raise ValueError("insufficient test windows")


@t.inference_mode()
def audit(source, corpus, weights, output):
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    teacher = GPT2LMHeadModel.from_pretrained(
        source, local_files_only=True, attn_implementation="eager"
    ).eval()
    student = paired_stage(teacher, True, 6, anchored=True)
    student.load_state_dict(t.load(weights, weights_only=True))
    rows = []
    for prefix in (16, 64, 128):
        tokens = windows(corpus, tokenizer, prefix + 4, 1701 + prefix)
        for name, model in (("teacher", teacher), ("student", student)):
            full = model(tokens, use_cache=False).logits[:, -4:]
            prefill = model(tokens[:, :prefix], use_cache=True, logits_to_keep=1)
            appended = model(
                tokens[:, prefix:],
                past_key_values=prefill.past_key_values,
                use_cache=True,
            )
            cache = appended.past_key_values
            assert len(cache.layers) == model.config.n_layer
            assert cache.get_seq_length() == prefix + 4
            assert (
                len({layer.keys.data_ptr() for layer in cache.layers})
                == model.config.n_layer
            )
            assert (
                len({layer.values.data_ptr() for layer in cache.layers})
                == model.config.n_layer
            )
            t.testing.assert_close(full, appended.logits, rtol=1e-4, atol=3e-4)
            error = (full - appended.logits).abs()
            rows.append(
                dict(
                    model=name,
                    prefix=prefix,
                    batch=len(tokens),
                    appended=4,
                    cache_bytes=cache_size(cache),
                    max_abs_logit_error=error.max().item(),
                    top1_matches=int(
                        (full.argmax(-1) == appended.logits.argmax(-1)).sum()
                    ),
                )
            )
    with weights.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    output.write_text(
        json.dumps(
            dict(torch=t.__version__, checkpoint_sha256=digest, rows=rows), indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("source", "corpus", "weights", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    t.set_num_threads(1)
    audit(args.source, args.corpus, args.weights, args.output)
