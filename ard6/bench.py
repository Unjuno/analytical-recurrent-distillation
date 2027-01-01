from .model import run as routed, now
from .deep import forward
from pathlib import Path
import sys, io, json, weakref, platform
import numpy as np
import torch as t
import sklearn

# Ported from Phase 5, ignore mode strings and container metadata
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves


class Peak(TorchDispatchMode):
    def __init__(self, p, x):
        super().__init__()
        self.ignore = {
            u.untyped_storage().data_ptr()
            for u in tree_leaves((p, x))
            if isinstance(u, t.Tensor)
        }
        self.live = {}
        self.peak = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        res = func(*args, **(kwargs or {}))
        for u in tree_leaves(res):
            if isinstance(u, t.Tensor):
                st = u.untyped_storage()
                key = st.data_ptr()
                if key not in self.ignore:
                    self.live[key] = (weakref.ref(st), st.nbytes())
        self.live = {k: v for k, v in self.live.items() if v[0]() is not None}
        self.peak = max(self.peak, sum(v[1] for v in self.live.values()))
        return res


def metrics(l, y, ref, h, target):
    k = min(3, l.shape[1])

    def top(z):
        return z.topk(k).indices.sort(1).values

    return dict(
        acc=(l.argmax(1) == y).float().mean().item(),
        agree=(l.argmax(1) == ref.argmax(1)).float().mean().item(),
        topk=(top(l) == top(ref)).all(1).float().mean().item(),
        kl=(ref.softmax(1) * (ref.log_softmax(1) - l.log_softmax(1)))
        .sum(1)
        .mean()
        .item(),
        mse=(h - target).square().mean().item(),
    )


def measure(p, x, c):
    b, d = x.shape
    mode = p["mode"]
    deep = "layers" in p
    run = forward if deep else routed
    probe = Peak(p, x)
    with probe:
        run(p, x)
    for _ in range(10):
        run(p, x)
    us = []
    for _ in range(31):
        start = now()
        run(p, x)
        us.append((now() - start) * 1e6)
    router = []
    for _ in range(0 if deep else 11):
        clock = []
        run(p, x, clock=clock)
        router.append(sum(z - a for a, z in zip(clock[::2], clock[1::2])) * 1e6)
    calls = run(p, x, True)[2]
    if deep:
        width = len(p["layers"][0][1])
        mac = d * width + calls * width**2 + width * c
        depth = calls + 2
    elif mode == "teacher":
        mac = d * 128 + 4 * 128**2 + 128 * c
        depth = 6
    else:
        routers = 0 if "R" not in p else 4 if mode == "dynamic" else 1
        mac = (
            d * 128
            + 128 * 32
            + 32 * c
            + calls * (512 if mode == "rank" else 1024)
            + routers * (len(p["R"][1]) * 32 if routers else 0)
        )
        depth = (
            3
            + routers
            + (6 if mode in ("cost", "dict") else 4 if mode == "rank" else int(calls))
        )
    ts = [a for a in tree_leaves(p) if isinstance(a, t.Tensor)]
    weights = sum(a.nbytes for a in ts)
    buf = io.BytesIO()
    t.save(p, buf)
    return dict(
        batch=b,
        us=float(np.median(us)),
        throughput=b * 1e6 / np.median(us),
        router_us=float(np.median(router)) if router else 0.0,
        calls=calls,
        depth=depth,
        mac=mac,
        flops=2 * mac,
        params=sum(a.numel() for a in ts if a.is_floating_point()),
        file_bytes=buf.tell(),
        weights=weights,
        work=probe.peak,
        peak=weights + probe.peak,
        samples=us,
    )


@t.no_grad()
def main(src, dest):
    root = Path(dest)
    root.mkdir(parents=True)
    cpu = Path("/proc/cpuinfo").read_text().split("\n\n")[0]
    env = dict(
        cpu=[l for l in cpu.splitlines() if "model name" in l or "MHz" in l],
        python=sys.version,
        platform=platform.platform(),
        numpy=np.__version__,
        torch=t.__version__,
        sklearn=sklearn.__version__,
        cuda=t.cuda.is_available(),
        backend=t.__config__.show(),
        threads=t.get_num_threads(),
        interop=t.get_num_interop_threads(),
        dtype="float32",
        warmup=10,
        samples=31,
    )
    (root / "environment.json").write_text(json.dumps(env, indent=2))
    paths = sorted(Path(src).glob("*.pt"))
    assert len(paths) in (5, 15)
    for path in paths:
        task, s = path.stem.split("-")
        models, times, x, y, choice = t.load(path, weights_only=True)
        deep = "layers" in models["teacher"]
        run = forward if deep else routed
        ref, h, _ = run(models["teacher"], x, True)
        target = h if deep else h @ models["single"]["P"]
        raw = {"y": y.numpy()}
        rows = []
        for name, p in models.items():
            l, h, calls = run(p, x, True)
            if name == "teacher":
                h = target
            h = h[:, : target.shape[1]]
            raw[name] = l.numpy()
            raw[name + "_mse"] = (h - target).square().mean(1).numpy()
            score = metrics(l, y, ref, h, target)
            for b in (1, 8, 32, 128):
                rows.append(
                    dict(
                        task=task,
                        seed=int(s),
                        method=name,
                        test_calls=calls,
                        **score,
                        **measure(p, x[:b], ref.shape[1]),
                    )
                )
        np.savez_compressed(root / (path.stem + ".npz"), **raw)
        (root / (path.stem + ".json")).write_text(
            json.dumps(
                dict(
                    seconds=times,
                    rows=rows,
                    **(
                        {"validation_counts": choice}
                        if deep
                        else {"gain_indices": choice}
                    ),
                ),
                allow_nan=False,
            )
        )
        print(path, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
