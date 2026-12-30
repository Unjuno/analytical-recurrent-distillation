from .data import split
import torch as t
from torch import nn
from torch.nn import functional as F
import sys
from pathlib import Path
from time import perf_counter


def forward(p, x, trace=False):
    layers = p["layers"]
    h = F.linear(x, *layers[0]).relu()
    for i in range(p["calls"]):
        h = h + 0.25 * F.linear(h, *layers[1 + i % (len(layers) - 2)]).relu()
    logits = F.linear(h, *layers[-1])
    return (logits, h, p["calls"]) if trace else logits


def train(task, seed):
    x, y, c, (tr, va, te) = split(task, seed)
    X, Y, V = x[tr], y[tr], x[va]
    models = {}
    times = {}
    history = {}
    for mode in ("teacher", "shallow", "labels", "distill", "mix"):
        start = perf_counter()
        teacher = mode == "teacher"
        calls = 8 if teacher else 3
        count = calls if mode in ("teacher", "shallow") else 1
        t.manual_seed(seed)
        net = nn.ModuleList(
            [
                nn.Linear(x.size(1), 128),
                *[nn.Linear(128, 128) for _ in range(count)],
                nn.Linear(128, c),
            ]
        )
        p = dict(mode=mode, calls=calls, layers=[(a.weight, a.bias) for a in net])
        if not teacher:
            w = models["teacher"]["layers"]
            with t.no_grad():
                for j in [0, -1]:
                    for a, b in zip(p["layers"][j], w[j]):
                        a.copy_(b)
        opt = t.optim.AdamW(net.parameters(), lr=0.003)
        epochs = 30 if task == "shell" else 60
        scheduler = t.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        best = (-1, -1)
        history[mode] = []
        t.manual_seed(seed + 1000)
        mixgen = t.Generator().manual_seed(seed + 2000)
        for ep in range(epochs):
            for idx in t.randperm(len(X)).split(128 if task == "digits" else 512):
                u = X[idx]
                if mode == "mix":
                    alpha = t.rand((len(idx), 1), generator=mixgen) * 0.5
                    u = t.cat([u, u.lerp(u.roll(1, 0), alpha)])
                out = forward(p, u)
                if teacher or mode == "labels":
                    loss = F.cross_entropy(out, Y[idx])
                else:
                    ref = (
                        forward(models["teacher"], u)
                        if mode == "mix"
                        else train_logits[idx]
                    )
                    loss = 4 * F.cross_entropy(
                        out / 2, (ref / 2).softmax(1)
                    ) + 0.25 * F.cross_entropy(out, ref.argmax(1))
                opt.zero_grad()
                loss.backward()
                opt.step()
            scheduler.step()
            with t.no_grad():
                pred = forward(p, V).argmax(1)
                acc = int((pred == y[va]).sum())
                score = (acc if teacher else int((pred == val_top).sum()), acc)
                history[mode].append(score)
                if score > best:
                    best = score
                    models[mode] = dict(
                        p,
                        layers=[
                            tuple(a.detach().clone() for a in pair)
                            for pair in p["layers"]
                        ],
                    )
        if teacher:
            train_logits = forward(models[mode], X)
            val_top = forward(models[mode], V).argmax(1)
        times[mode] = perf_counter() - start
    return models, times, x[te], y[te], history


if __name__ == "__main__":
    root = Path(sys.argv[1])
    root.mkdir(parents=True, exist_ok=True)
    for s in range(201, 206):
        task = sys.argv[2]
        print(task, s, flush=True)
        with (root / f"{task}-{s}.pt").open("xb") as f:
            t.save(train(task, s), f)
