"""Compare exact-rate score selectors to finite-population random routing."""

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from .verify_gpt2_data import write_summary


def random_gain_distribution(gain, budget):
    """Probability that a uniform exact-budget subset changes count by g."""
    positive, negative = gain.count(1), gain.count(-1)
    neutral = len(gain) - positive - negative
    total = math.comb(len(gain), budget)
    dist = defaultdict(int)
    for up in range(min(positive, budget) + 1):
        for down in range(min(negative, budget - up) + 1):
            rest = budget - up - down
            if 0 <= rest <= neutral:
                dist[up - down] += (
                    math.comb(positive, up)
                    * math.comb(negative, down)
                    * math.comb(neutral, rest)
                )
    assert sum(dist.values()) == total
    return {k: v / total for k, v in dist.items()}


def quantile(dist, probability):
    cdf = 0.0
    for gain, p in sorted(dist.items()):
        cdf += p
        if cdf >= probability:
            return gain
    return max(dist)


def verify(output, prior):
    rows = []
    distributions = {}
    for seed in range(2601, 2606):
        replay = json.loads((output / f"{seed}.json").read_text())
        raw = (prior / f"{seed}.json").read_bytes()
        original = json.loads(raw)
        assert replay["seed"] == original["seed"] == seed
        assert replay["checkpoint"] == original["checkpoint"]
        assert replay["fit_sha256"] == hashlib.sha256(raw).hexdigest()
        baseline, fixed, learned = (
            original["results"][x] for x in ("baseline", "fixed", "routed")
        )
        assert replay["baseline_ids"] == baseline["ids"]
        margin = replay["margins"]
        teacher = original["teacher"]
        n = len(teacher)
        assert len(margin) == n == 384 and all(
            m >= 0 and math.isfinite(m) for m in margin
        )
        learned_idx = {i for i, flag in enumerate(learned["mask"]) if flag}
        k = len(learned_idx)
        ranking = sorted(range(n), key=lambda i: (margin[i], i))
        masks = dict(
            learned=learned_idx,
            small_margin=set(ranking[:k]),
            large_margin=set(ranking[n - k :]),
        )
        base_hit = [b == y for b, y in zip(baseline["ids"], teacher, strict=True)]
        gain = [
            int(f == y) - int(b)
            for f, y, b in zip(fixed["ids"], teacher, base_hit, strict=True)
        ]
        base100 = [r <= 100 for r in baseline["rank"]]
        gain100 = [
            int(f <= 100) - int(b) for f, b in zip(fixed["rank"], base100, strict=True)
        ]
        dist = random_gain_distribution(gain, k)
        distributions[seed] = dist
        expected = k * sum(gain) / n
        assert math.isclose(
            sum(x * p for x, p in dist.items()), expected, abs_tol=1e-12
        )
        row = dict(
            seed=seed,
            budget=k,
            baseline_agreement=sum(base_hit) / n,
            fixed_agreement=(sum(base_hit) + sum(gain)) / n,
            random_agreement=(sum(base_hit) + expected) / n,
            random_top100=(sum(base100) + k * sum(gain100) / n) / n,
            random_gain_lo95=quantile(dist, 0.025),
            random_gain_hi95=quantile(dist, 0.975),
            oracle_agreement=(sum(base_hit) + sum(sorted(gain, reverse=True)[:k])) / n,
        )
        for name, selected in masks.items():
            assert len(selected) == k
            if name == "learned":
                assert [
                    fixed["ids"][i] if i in selected else baseline["ids"][i]
                    for i in range(n)
                ] == learned["ids"]
            change = sum(gain[i] for i in selected)
            row[f"{name}_rescues"] = sum(gain[i] == 1 for i in selected)
            row[f"{name}_breaks"] = sum(gain[i] == -1 for i in selected)
            row[f"{name}_agreement"] = (sum(base_hit) + change) / n
            row[f"{name}_top100"] = (
                sum(base100) + sum(gain100[i] for i in selected)
            ) / n
            row[f"{name}_minus_random"] = (change - expected) / n
        row["learned_minus_small_margin"] = (
            row["learned_agreement"] - row["small_margin_agreement"]
        )
        row["learned_minus_large_margin"] = (
            row["learned_agreement"] - row["large_margin_agreement"]
        )
        rows.append(row)
    write_summary(output, "paired", rows)
    combined = {0: 1.0}
    for dist in distributions.values():
        next_dist = defaultdict(float)
        for a, pa in combined.items():
            for b, pb in dist.items():
                next_dist[a + b] += pa * pb
        combined = next_dist
    observed = sum(row["learned_rescues"] - row["learned_breaks"] for row in rows)
    summary = dict(
        learned_net_gain=observed,
        expected_random_gain=sum(k * p for k, p in combined.items()),
        random_gain_lo95=quantile(combined, 0.025),
        random_gain_hi95=quantile(combined, 0.975),
        random_probability_at_least_learned=sum(
            p for k, p in combined.items() if k >= observed
        ),
    )
    (output / "random-aggregate.json").write_text(
        json.dumps(summary, indent=2) + chr(10)
    )
    with (output / "exact-random.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("seed", "top1_count_change", "probability"))
        for seed, dist in distributions.items():
            writer.writerows((seed, k, p) for k, p in sorted(dist.items()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("prior", type=Path)
    args = parser.parse_args()
    verify(args.output, args.prior)
