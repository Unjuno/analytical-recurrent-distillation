"""Synthetic contextual classification with a frozen attention front end."""

import argparse
import copy
import json
from pathlib import Path
from time import perf_counter

import torch as t
from torch import nn
from torch.nn import functional as F


class Context(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.embedding = nn.Embedding(8, width)
        self.position = nn.Parameter(t.randn(6, width) * 0.1)
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.norm = nn.LayerNorm(width)

    def forward(self, tokens):
        h = self.embedding(tokens) + self.position
        return self.norm(h + self.attention(h, h, h, need_weights=False)[0])[:, -1]


class Network(nn.Module):
    def __init__(self, context, blocks, calls):
        super().__init__()
        self.context = context
        self.blocks = nn.ModuleList(blocks)
        self.calls = calls
        self.readout = nn.Linear(32, 8)

    def forward(self, tokens):
        h = self.context(tokens)
        for step in range(self.calls):
            h = h + 0.25 * self.blocks[step % len(self.blocks)](h)
        return self.readout(h)


def block():
    return nn.Sequential(
        nn.LayerNorm(32), nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32)
    )


def dataset(seed):
    generator = t.Generator().manual_seed(seed)
    # Draw unique base-eight sequences, then retrieve position selected by final token.
    codes = t.randperm(8**6, generator=generator)[:10240]
    tokens = (codes[:, None] // (8 ** t.arange(6))) % 8
    labels = tokens[t.arange(len(tokens)), tokens[:, -1] % 5]
    return [
        (x, y)
        for x, y in zip(
            tokens.split([8192, 1024, 1024]), labels.split([8192, 1024, 1024])
        )
    ]


def optimize(model, data, reference=None, epochs=25):
    (x, labels), (vx, vy), _ = data
    optimizer = t.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=0.003
    )
    if reference is not None:
        with t.no_grad():
            targets = reference(x)
            val_top = reference(vx).argmax(1)
    best = (-1, -1)
    history = []
    start = perf_counter()
    for _ in range(epochs):
        model.train()
        for ix in t.randperm(len(x)).split(256):
            logits = model(x[ix])
            loss = (
                F.cross_entropy(logits, labels[ix])
                if reference is None
                else (
                    4 * F.cross_entropy(logits / 2, (targets[ix] / 2).softmax(1))
                    + 0.25 * F.cross_entropy(logits, targets[ix].argmax(1))
                )
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with t.no_grad():
            top = model(vx).argmax(1)
            acc = int((top == vy).sum())
            score = (acc if reference is None else int((top == val_top).sum()), acc)
        history.append(score)
        if score > best:
            best = score
            checkpoint = copy.deepcopy(model.state_dict())
    model.load_state_dict(checkpoint)
    return history, perf_counter() - start


def run(seed, output, checkpoints=None):
    t.manual_seed(seed)
    data = dataset(seed)
    teacher = Network(Context(), [block() for _ in range(8)], 8)
    records = {"teacher": optimize(teacher, data)}
    models = {"teacher": teacher}
    for name, unique in (("untied", 3), ("shared", 1)):
        t.manual_seed(seed + 1000)
        model = Network(
            copy.deepcopy(teacher.context).requires_grad_(False),
            [block() for _ in range(unique)],
            3,
        )
        model.readout.load_state_dict(teacher.readout.state_dict())
        records[name] = optimize(model, data, teacher)
        models[name] = model
    if checkpoints is not None:
        checkpoints.mkdir(parents=True, exist_ok=True)
        t.save(
            {name: model.state_dict() for name, model in models.items()},
            checkpoints / f"{seed}.pt",
        )
    x, y = data[-1]
    with t.inference_mode():
        target = teacher(x)
        scores = {}
        for name, model in models.items():
            logits = model(x)
            scores[name] = dict(
                accuracy=(logits.argmax(1) == y).float().mean().item(),
                agreement=(logits.argmax(1) == target.argmax(1)).float().mean().item(),
                kl=F.kl_div(
                    logits.log_softmax(1), target.softmax(1), reduction="batchmean"
                ).item(),
                parameters=sum(p.numel() for p in model.parameters()),
                unique_ffns=len(model.blocks),
                calls=model.calls,
                validation=records[name][0],
                train_seconds=records[name][1],
            )
        t.save(
            {"y": y, **{name: model(x) for name, model in models.items()}},
            output / f"{seed}-logits.pt",
        )
    (output / f"{seed}.json").write_text(json.dumps(scores, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("--checkpoints", type=Path)
    args = parser.parse_args()
    t.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / f"{args.seed}.json").exists():
        parser.error("seed already recorded")
    run(args.seed, args.output, args.checkpoints)
