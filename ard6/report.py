import csv, json, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt


def report(root):
    groups = defaultdict(list)
    deep = (root / "digits-201.json").exists()
    boundary = (root / "digits-301.json").exists()
    bisect = (root / "digits-401.json").exists()
    mixture = (root / "digits-501.json").exists()
    local = (root / "digits-601.json").exists()
    hybrid = (root / "digits-701.json").exists()
    trajectory = (root / "digits-801.json").exists()
    anneal = (root / "digits-901.json").exists()
    fitted = (root / "digits-1001.json").exists()
    freeze = (root / "digits-1101.json").exists()
    step_bias = (root / "digits-1201.json").exists()
    ranking = (root / "digits-1301.json").exists()
    calibration = (root / "digits-1401.json").exists()
    trajectory = (
        trajectory or calibration or ranking or anneal or fitted or freeze or step_bias
    )
    boundary = boundary or bisect or mixture or local or hybrid or trajectory
    deep = deep or boundary
    first = (
        1401
        if calibration
        else 1301
        if ranking
        else 1201
        if step_bias
        else 1101
        if freeze or step_bias
        else 1001
        if fitted
        else 901
        if anneal
        else 801
        if trajectory
        else 701
        if hybrid
        else 601
        if local
        else 501
        if mixture
        else 401
        if bisect
        else 301
        if boundary
        else 201
        if deep
        else 101
    )
    for f in sorted(root.glob("*-*.json")):
        data = json.loads(f.read_text())
        rows = data["rows"]
        with np.load(f.with_suffix(".npz")) as raw:
            for r in rows:
                b, m = r["batch"], r["method"]
                z = raw[m].argmax(1)
                for k, val in [
                    ("acc", z == raw["y"]),
                    ("agree", z == raw["teacher"].argmax(1)),
                    ("mse", raw[m + "_mse"]),
                ]:
                    np.testing.assert_allclose(val.mean(), r[k], atol=1e-6, rtol=1e-5)
                ref = next(
                    a for a in rows if a["method"] == "teacher" and a["batch"] == b
                )
                r.update(
                    drop_pp=100 * (ref["acc"] - r["acc"]),
                    depth_saved=1 - r["depth"] / ref["depth"],
                    speedup=ref["us"] / r["us"],
                    memory_ratio=r["peak"] / ref["peak"],
                    stage_seconds=data["seconds"][m],
                    projection_seconds=data["seconds"].get("projection", 0.0),
                )
                r["passed"] = int(
                    (not deep or ref["acc"] >= 0.95 - 1e-7)
                    and r["agree"] >= 0.99
                    and r["drop_pp"] <= 0.5
                    and r["depth_saved"] >= 0.5
                    and r["speedup"] > 1
                    and r["memory_ratio"] < 1
                    and r["file_bytes"] < ref["file_bytes"]
                )
                groups[r["task"], m, b].append(r)
    assert len(groups) == (
        20
        if freeze or step_bias
        else 16
        if mixture or local or hybrid or trajectory
        else 12
        if bisect
        else 24
        if boundary
        else 60
        if deep
        else 156
    )
    with (root / "summary.csv").open("w") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow("task method batch metric mean median min max lo95 hi95".split())
        for key, rows in groups.items():
            assert sorted(r["seed"] for r in rows) == list(range(first, first + 5))
            for k in rows[0]:
                if k in ("samples", "task", "method", "seed", "batch"):
                    continue
                x = np.array([r[k] for r in rows])
                a = x.mean()
                e = 2.776445 * x.std(ddof=1) / np.sqrt(5)
                w.writerow([*key, k, a, np.median(x), min(x), max(x), a - e, a + e])
    tasks = ["digits"] if boundary else ["digits", "shell", "spiral"]
    fig, axes = plt.subplots(
        1,
        len(tasks),
        figsize=(5 if boundary else 13, 5),
        sharey=True,
        layout="constrained",
        squeeze=False,
    )
    axes = axes[0]
    for ax, task in zip(axes, tasks):
        for b in (1, 8, 32, 128):
            g = {m: r for (t, m, n), r in groups.items() if t == task and b == n}
            ax.plot(
                [np.mean([i["speedup"] for i in v]) for v in g.values()],
                list(g),
                "o-",
                label=str(b),
            )
        ax.axvline(1, color="gray", ls="--")
        ax.set_title(task)
        ax.set_xlabel("Mean paired speedup (x)")
    axes[-1].legend(title="Batch")
    fig.savefig(root / "speed.png", dpi=130)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
