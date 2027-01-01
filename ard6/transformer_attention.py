"""Probe shared causal attention and per-iteration KV cache correctness."""

import argparse
import copy
import json
from pathlib import Path

import torch as t
from torch import nn
from torch.nn import functional as F

from .transformer_ffn import block, dataset, optimize


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(32)
        self.qkv = nn.Linear(32, 96)
        self.output = nn.Linear(32, 32)

    def forward(self, h, cache=None, incremental=False):
        b, length, _ = h.shape
        q, k, v = (
            self.qkv(self.norm(h)).reshape(b, length, 3, 4, 8).permute(2, 0, 3, 1, 4)
        )
        if cache is not None:
            k = t.cat((cache[0], k), dim=-2)
            v = t.cat((cache[1], v), dim=-2)
        update = F.scaled_dot_product_attention(q, k, v, is_causal=not incremental)
        return h + 0.25 * self.output(update.transpose(1, 2).reshape(b, length, 32)), (
            k,
            v,
        )


class Model(nn.Module):
    def __init__(self, unique, calls):
        super().__init__()
        self.embed = nn.Embedding(8, 32)
        self.position = nn.Parameter(t.randn(6, 32) * 0.1)
        self.attention = nn.ModuleList(Attention() for _ in range(unique))
        self.calls = calls
        self.ffn = block()
        self.readout = nn.Linear(32, 8)

    def all_logits(self, tokens):
        h = self.embed(tokens) + self.position[: tokens.shape[1]]
        for step in range(self.calls):
            h, _ = self.attention[step % len(self.attention)](h)
        return self.readout(h + 0.25 * self.ffn(h))

    def forward(self, tokens):
        return self.all_logits(tokens)[:, -1]

    def token(self, token, position, caches):
        h = self.embed(token) + self.position[position]
        updated = []
        for step, cache in enumerate(caches):
            h, kv = self.attention[step % len(self.attention)](
                h, cache, incremental=True
            )
            updated.append(kv)
        return self.readout(h + 0.25 * self.ffn(h)), updated


@t.inference_mode()
def check_cache(model, tokens):
    caches = [None] * model.calls
    steps = []
    full = model.all_logits(tokens)
    for i, column in enumerate(tokens.split(1, dim=1)):
        prediction, caches = model.token(column, i, caches)
        steps.append(prediction)
        assert all(k.shape[-2] == i + 1 and v.shape[-2] == i + 1 for k, v in caches)
        assert len({k.data_ptr() for k, _ in caches}) == model.calls
    incremental = t.cat(steps, dim=1)
    t.testing.assert_close(full, incremental, atol=3e-5, rtol=1e-5)
    return dict(
        cache_max_error=(full - incremental).abs().max().item(),
        cache_top1=(full.argmax(-1) == incremental.argmax(-1)).float().mean().item(),
        cache_bytes=sum(k.nbytes + v.nbytes for k, v in caches) // len(tokens),
    )


def run(seed, output):
    t.manual_seed(seed)
    data = dataset(seed)
    teacher = Model(4, 4)
    records = {"teacher": optimize(teacher, data)}
    models = {"teacher": teacher}
    for name, unique in (("untied", 2), ("shared", 1)):
        t.manual_seed(seed + 1000)
        model = Model(unique, 2)
        for component in ("embed", "ffn", "readout"):
            getattr(model, component).load_state_dict(
                copy.deepcopy(getattr(teacher, component).state_dict())
            )
            getattr(model, component).requires_grad_(False)
        with t.no_grad():
            model.position.copy_(teacher.position)
            model.position.requires_grad_(False)
        records[name] = optimize(model, data, teacher)
        models[name] = model
    x, y = data[-1]
    with t.inference_mode():
        logits = {name: model(x) for name, model in models.items()}
        ref = logits["teacher"]
        stats = {}
        for name, model in models.items():
            out = logits[name]
            stats[name] = dict(
                accuracy=(out.argmax(1) == y).float().mean().item(),
                agreement=(out.argmax(1) == ref.argmax(1)).float().mean().item(),
                kl=F.kl_div(
                    out.log_softmax(1), ref.softmax(1), reduction="batchmean"
                ).item(),
                validation=records[name][0],
                train_seconds=records[name][1],
                parameters=sum(p.numel() for p in model.parameters()),
                calls=model.calls,
                **check_cache(model, x),
            )
        t.save({"y": y, **logits}, output / f"{seed}-logits.pt")
        t.save(
            {name: model.state_dict() for name, model in models.items()},
            output / f"{seed}-models.pt",
        )
    (output / f"{seed}.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    t.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / f"{args.seed}.json").exists():
        parser.error("seed already recorded")
    run(args.seed, args.output)
