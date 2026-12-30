from .data import split
from experiments.phase05_dynamic_routing.experiment import train, teach, project
import torch as t
import torch.nn.functional as F
from sklearn.cluster import KMeans
from time import perf_counter as now


def compose(M, b):
    return (M[None] @ M[:, None]).flatten(0, 1), (
        (M[None] @ b[:, None, :, None]).squeeze(-1) + b[None]
    ).flatten(0, 1)


def fit_bank(z, k, s):
    u, v = t.cat(z[:-1]), t.cat(z[1:])
    center = t.tensor(
        KMeans(k, n_init=3, random_state=s).fit(u.numpy()).cluster_centers_
    ).float()
    R = (2 * center, -center.square().sum(1))
    labels = F.linear(u.float(), *R).argmax(1)
    bank = []
    for i in range(k):
        a = u[labels == i]
        U = F.pad(a, (0, 1), value=1)
        bank.append(
            t.eye(33, dtype=t.double)[:, :32]
            + t.linalg.solve(U.T @ U + 0.01 * t.eye(33), U.T @ (v[labels == i] - a))
        )
    B = t.stack(bank).float()
    return R, (B[:, :32].mT.contiguous(), B[:, 32].clone())


def pairs(ids):
    return 4 * ids[:, ::2] + ids[:, 1::2]


def step(h, bank, i):
    M, b = bank
    return (M[i] @ h.unsqueeze(-1)).squeeze(-1) + b[i]


def predict(h, R):
    return F.linear(h, *R).reshape(-1, 4, 4).argmax(2)


def run(p, x, trace=False, clock=None):
    mode = p["mode"]
    if mode == "teacher":
        w = p["w"]
        if trace:
            return teach(w, x), teach(w, x, True)[-1], 4
        return teach(w, x)
    h = F.linear(x, *p["input"]).relu() @ p["P"]
    M, b = p["bank"]
    calls = 4

    def mark():
        if clock is not None:
            clock.append(now())

    if mode in ("loop", "kd"):
        for _ in range(4):
            h = h + 0.25 * F.linear(h, M, b).relu()
    elif mode == "single":
        for _ in range(4):
            h = F.linear(h, M[0], b[0])
    elif mode == "dynamic":
        for _ in range(4):
            mark()
            i = F.linear(h, *p["R"]).argmax(1)
            mark()
            h = step(h, (M, b), i)
    elif mode in ("fixed", "gain"):
        mark()
        i = F.linear(h, *p["R"]).argmax(1)
        mark()
        calls = 2 if mode == "gain" else 4
        for _ in range(calls):
            h = step(h, (M, b), i)
    else:
        mark()
        ids = predict(h, p["R"])
        if mode in ("compose", "rank", "dict", "cost"):
            ids = pairs(ids)
            calls = 2
        mark()
        for i in ids.unbind(1):
            if mode in ("dict", "cost"):
                mark()
                j = p["lookup"][i]
                miss = t.where(j < 0)[0]
                mark()
                out = step(h, p["cache"], j.clamp_min(0))
                if len(miss):
                    a = i[miss]
                    out[miss] = step(step(h[miss], (M, b), a // 4), (M, b), a % 4)
                    calls += 2 * len(miss) / len(x)
                h = out
            elif mode == "rank":
                h = h + step(step(h, p["right"], i), (M, b), i)
            else:
                h = step(h, (M, b), i)
    logits = F.linear(h, *p["end"])
    return (logits, h, calls) if trace else logits


def optimize(params, n, loss):
    params = [a.clone().requires_grad_() for a in params]
    opt = t.optim.Adam(params, lr=0.01)
    for _ in range(18):
        for ix in t.randperm(n).split(256):
            opt.zero_grad()
            loss(ix, *params).backward()
            opt.step()
    return tuple(a.detach() for a in params)


def build(task, s):
    x, y, c, (tr, va, te) = split(task, s)
    X, Y = x[tr], y[tr]
    start = now()
    w = train(task, s, X, Y, len(X), c)
    models = {"teacher": dict(mode="teacher", w=w)}
    times = {"teacher": now() - start}
    start = now()
    P, z = project(w, X)
    base = dict(input=w[0], P=P, end=(w[-1][0] @ P, w[-1][1]))
    H = z[0].float()
    T = teach(w, X)
    times["projection"] = now() - start

    def add(name, **kw):
        nonlocal start
        models[name] = dict(base, mode=name, **kw)
        times[name] = now() - start
        start = now()

    start = now()
    initial = (t.randn(32, 32) * 0.05, t.zeros(32))
    for name in ("loop", "kd"):

        def loss(ix, A, b):
            h = H[ix]
            for _ in range(4):
                h = h + 0.25 * F.linear(h, A, b).relu()
            l = F.linear(h, *base["end"])
            ce = F.cross_entropy(l, Y[ix])
            return (
                ce
                if name == "loop"
                else 0.2 * ce + 0.8 * F.cross_entropy(l, T[ix].softmax(1))
            )

        t.manual_seed(s)
        add(name, bank=optimize(initial, len(X), loss))
    add("single", bank=fit_bank(z, 1, s)[1])
    R, B = fit_bank(z, 4, s)
    add("fixed", R=R, bank=B)
    add("dynamic", R=R, bank=B)
    h = H
    ids = []
    for _ in range(4):
        i = F.linear(h, *R).argmax(1)
        ids.append(i)
        h = step(h, B, i)
    U = F.pad(z[0], (0, 1), value=1)
    A = t.linalg.solve(
        U.T @ U + 0.01 * t.eye(33),
        U.T @ F.one_hot(t.stack(ids, 1), 4).flatten(1).double(),
    ).float()
    seq = (A[:-1].T.contiguous(), A[-1].clone())
    add("sequence", R=seq, bank=B)
    J, q = compose(*B)
    add("compose", R=seq, bank=(J, q))
    u, d, v = t.linalg.svd(J - t.eye(32))
    add(
        "rank",
        R=seq,
        bank=((u[:, :, :8] * d[:, None, :8]).contiguous(), q),
        right=(v[:, :8].contiguous(), t.zeros(16, 8)),
    )
    freq = pairs(predict(H, seq)).flatten().bincount(minlength=16).topk(4).indices
    lookup = t.full((16,), -1)
    lookup[freq] = t.arange(4)
    cache = dict(cache=(J[freq], q[freq]), lookup=lookup)
    add("dict", R=seq, bank=B, **cache)
    for name, lam in [("output", 0.0), ("cost", 0.25)]:

        def route_loss(ix, A, b):
            h = H[ix]
            prob = F.linear(h, A, b).view(-1, 4, 4).softmax(2)
            hard = F.one_hot(prob.argmax(2), 4) - prob.detach() + prob
            for mask in hard.unbind(1):
                h = ((h @ B[0].mT + B[1][:, None]) * mask.T[:, :, None]).sum(0)
            l = F.linear(h, *base["end"])
            joint = prob[:, ::2, :, None] * prob[:, 1::2, None, :]
            hit = joint.flatten(2)[:, :, freq].sum(2).mean()
            return (
                F.cross_entropy(l, T[ix].argmax(1))
                + 0.2 * F.cross_entropy(l, T[ix].softmax(1))
                + lam * 4 * (1 - hit)
            )

        t.manual_seed(s)
        route = optimize(seq, len(X), route_loss)
        add(name, R=route, bank=B, **(cache if lam else {}))
    # Select residual gain separately by initial cluster, then square exactly.
    V = x[va]
    target = teach(w, V).argmax(1)
    groups = F.linear(F.linear(V, *w[0]).relu() @ P, *R).argmax(1)
    options = []
    scores = []
    for g in [1.0, 0.75, 1.25]:
        D, e = compose(t.eye(32) + g * (B[0] - t.eye(32)), g * B[1])
        bank = (D[::5].clone(), e[::5].clone())
        options.append(bank)
        ok = run(dict(base, mode="gain", bank=bank, R=R), V).argmax(1) == target
        scores.append(t.bincount(groups[ok], minlength=4))
    choice = t.stack(scores).argmax(0)
    add("gain", R=R, bank=tuple(t.stack(a)[choice, t.arange(4)] for a in zip(*options)))
    return models, times, x[te], y[te], choice.tolist()
