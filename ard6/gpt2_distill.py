"""Fold locally trained low-rank corrections into six-call GPT-2 students."""

import argparse
import copy
import json
from pathlib import Path
from time import perf_counter

import pyarrow.parquet as pq
import torch as t
from torch import nn
from torch.nn import functional as F
import transformers
from transformers import AutoTokenizer, GPT2LMHeadModel

from .gpt2_pilot import PROMPTS, decode, six_stage


class Adapter(nn.Module):
    def __init__(self, original, rank=16):
        super().__init__()
        self.original = original
        self.left = nn.Parameter(
            original.weight.new_empty(original.weight.shape[0], rank)
        )
        self.right = nn.Parameter(
            original.weight.new_zeros(rank, original.weight.shape[1])
        )
        nn.init.normal_(self.left, std=0.02)

    def forward(self, x):
        return self.original(x) + (x @ self.left) @ self.right

    @t.no_grad()
    def fold(self):
        self.original.weight.add_(self.left @ self.right)
        return self.original


def windows(root, tokenizer, split, seed, count):
    rows = pq.read_table(root / f"{split}.parquet", columns=["text"])[
        "text"
    ].to_pylist()
    generator = t.Generator().manual_seed(seed)
    values = []
    for index in t.randperm(len(rows), generator=generator).tolist():
        text = rows[index].strip()
        if text.startswith("=") or len(text) < 80:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) < 17:
            continue
        start = int(t.randint(len(ids) - 16, (), generator=generator))
        values.append(ids[start : start + 17])
        if len(values) == count:
            return t.tensor(values)
    raise ValueError(f"insufficient sequences in {split}")


@t.no_grad()
def teacher_states(model, tokens, boundaries=(0, 2, 4, 6, 8, 10)):
    traced = []
    hook = model.transformer.h[-1].register_forward_hook(
        lambda _, args, output: traced.append(
            output[0] if isinstance(output, tuple) else output
        )
    )
    try:
        result = model.transformer(tokens, use_cache=False, output_hidden_states=True)
    finally:
        hook.remove()
    return [result.hidden_states[i] for i in boundaries] + [traced[0]]


def execute(block, h):
    result = block(h, use_cache=False)
    return result[0] if isinstance(result, tuple) else result


def fit_pair(model, group, source, validation, shared, seed, steps, offset=0):
    first, second = model.transformer.h[offset + 2 * group : offset + 2 * group + 2]
    adapters = []
    for left, right in ((first.attn, second.attn), (first.mlp, second.mlp)):
        for projection in (
            ("c_attn", "c_proj") if left is first.attn else ("c_fc", "c_proj")
        ):
            a = Adapter(getattr(left, projection))
            setattr(left, projection, a)
            b = a if shared else Adapter(getattr(right, projection))
            if not shared:
                b.left.data.copy_(a.left.data)
            setattr(right, projection, b)
            adapters.append((left, right, projection, a, b))
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = t.optim.AdamW(params, lr=0.003)
    generator = t.Generator().manual_seed(seed + group)
    a, b, c = source[2 * group : 2 * group + 3]
    va, vb, vc = validation[2 * group : 2 * group + 3]

    def loss(x, target1, target2):
        mid = execute(first, x)
        out = execute(second, mid)
        return 0.5 * (
            (mid - target1).square().mean() / target1.square().mean().clamp_min(1e-6)
            + (out - target2).square().mean() / target2.square().mean().clamp_min(1e-6)
        )

    history = []
    best = None
    for step in range(steps + 1):
        if step % 4 == 0 or step == steps:
            with t.no_grad():
                score = float(loss(va, vb, vc))
            history.append((step, score))
            if best is None or score < best[0]:
                best = (score, step, [p.detach().clone() for p in params])
        if step < steps:
            index = t.randint(len(a), (4,), generator=generator)
            optimizer.zero_grad()
            loss(a[index], b[index], c[index]).backward()
            optimizer.step()
    with t.no_grad():
        for p, target in zip(params, best[2]):
            p.copy_(target)
    probe = va[:2]
    with t.no_grad():
        expected = execute(second, execute(first, probe))
        for left, right, projection, a, b in adapters:
            setattr(left, projection, a.fold())
            if not shared:
                b.fold()
            setattr(right, projection, b.original)
        actual = execute(second, execute(first, probe))
        t.testing.assert_close(expected, actual, atol=2e-4, rtol=2e-5)
    return dict(
        selected_step=best[1],
        validation=history,
        trainable_parameters=sum(p.numel() for p in params),
    )


@t.inference_mode()
def score(model, teacher_logits, test):
    logits = model(test[:, :-1], use_cache=False).logits
    target = test[:, 1:]
    return dict(
        agreement=(logits.argmax(-1) == teacher_logits.argmax(-1))
        .float()
        .mean()
        .item(),
        nll=F.cross_entropy(logits.flatten(0, 1), target.flatten()).item(),
        kl=F.kl_div(
            logits.log_softmax(-1), teacher_logits.softmax(-1), reduction="batchmean"
        ).item()
        / target.shape[1],
        weight_parameters=sum(p.numel() for p in model.parameters()),
        token_top1=logits.argmax(-1).tolist(),
    )


def run(source, corpus, seed, steps, output):
    t.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    teacher = (
        GPT2LMHeadModel.from_pretrained(
            source, local_files_only=True, attn_implementation="eager"
        )
        .eval()
        .requires_grad_(False)
    )
    train, validation, test = [
        windows(corpus, tokenizer, name, seed + index * 10_000, count)
        for index, (name, count) in enumerate(
            (("train", 32), ("validation", 8), ("test", 24))
        )
    ]
    cache = (
        teacher_states(teacher, train[:, :-1]),
        teacher_states(teacher, validation[:, :-1]),
    )
    with t.no_grad():
        ref = teacher(test[:, :-1], use_cache=False).logits
    scores = {"teacher": score(teacher, ref, test)}
    prompts = [tokenizer(group[0], return_tensors="pt").input_ids for group in PROMPTS]
    expected = [decode(teacher, p, 8) for p in prompts]
    for shared in (False, True):
        name = "shared" if shared else "untied"
        model = six_stage(teacher, True)
        if not shared:
            for j in (1, 3, 5):
                model.transformer.h[j] = copy.deepcopy(model.transformer.h[j])
        model.eval().requires_grad_(False)
        baseline = score(model, ref, test)
        start = perf_counter()
        records = []
        for group in range(3):
            t.manual_seed(seed + group)
            records.append(fit_pair(model, group, *cache, shared, seed, steps))
        elapsed = perf_counter() - start
        generation = []
        for prompt, teacher_run in zip(prompts, expected):
            tokens, error, cache_agree, cache_bytes, _ = decode(model, prompt, 8)
            prefix = next(
                (i for i, (a, b) in enumerate(zip(tokens, teacher_run[0])) if a != b), 8
            )
            generation.append(
                dict(
                    tokens=tokens,
                    teacher_tokens=teacher_run[0],
                    prefix=prefix,
                    cache_error=error,
                    cache_agreement=cache_agree,
                    cache_bytes=cache_bytes,
                )
            )
        scores[name] = dict(
            baseline=baseline,
            trained=score(model, ref, test),
            adaptation_seconds=elapsed,
            layer_fits=records,
            generation=generation,
        )
    path = output / f"{seed}.json"
    path.write_text(
        json.dumps(
            dict(
                seed=seed,
                steps=steps,
                torch=t.__version__,
                transformers=transformers.__version__,
                revision=(source / "revision.txt").read_text().strip(),
                scores=scores,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("source", "corpus", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("--steps", type=int, default=24)
    args = parser.parse_args()
    t.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / f"{args.seed}.json").exists():
        parser.error("seed already recorded")
    run(args.source, args.corpus, args.seed, args.steps, args.output)
