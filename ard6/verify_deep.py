"""Check held-out logits and report paired differences in percentage points."""

import csv
import json
from pathlib import Path
import sys
import numpy as np


def verify(root):
    rows = []
    for task in ("digits", "shell", "spiral"):
        scores = []
        for seed in range(201, 206):
            stem = root / f"{task}-{seed}"
            data = json.loads(stem.with_suffix(".json").read_text())
            assert len(data["rows"]) == 20
            agreement = {}
            with np.load(stem.with_suffix(".npz")) as raw:
                ref = raw["teacher"].astype(float)

                def logprob(z):
                    return z - np.logaddexp.reduce(z, axis=1, keepdims=True)

                def top(z):
                    return np.sort(z.argsort(axis=1)[:, -3:], axis=1)

                lp = logprob(ref)
                for r in data["rows"]:
                    m = r["method"]
                    z = raw[m].astype(float)
                    assert (r["task"], r["seed"]) == (task, seed)
                    assert r["depth"] == (10 if m == "teacher" else 5)
                    assert r["calls"] == r["depth"] - 2
                    assert (
                        len(r["samples"]) == 31 and np.median(r["samples"]) == r["us"]
                    )
                    np.testing.assert_allclose(
                        r["kl"],
                        (np.exp(lp) * (lp - logprob(z))).sum(1).mean(),
                        atol=1e-6,
                        rtol=1e-5,
                    )
                    np.testing.assert_allclose(
                        r["topk"], (top(ref) == top(z)).all(1).mean(), atol=1e-6
                    )
                    agreement[m] = 100 * (ref.argmax(1) == z.argmax(1)).mean()
                    if m == "distill":
                        assert r["params"] < next(
                            q["params"]
                            for q in data["rows"]
                            if q["method"] == "shallow"
                        )
                scores.append(agreement)
        for a, b in [("distill", "labels"), ("distill", "shallow"), ("mix", "distill")]:
            x = np.array([s[a] - s[b] for s in scores])
            e = 2.776445 * x.std(ddof=1) / np.sqrt(5)
            rows.append([task, a, b, *x, x.mean(), x.mean() - e, x.mean() + e])
    with (root / "paired.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            "task method reference seed201 seed202 seed203 seed204 seed205 mean_pp lo95 hi95".split()
        )
        w.writerows(rows)


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
