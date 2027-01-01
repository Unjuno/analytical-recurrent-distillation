"""Audit the matched mining experiment and summarize held-out outcomes."""

import argparse
import json
from itertools import combinations
from pathlib import Path
from statistics import mean

from .verify_gpt2_data import write_summary
from .verify_gpt2_generation_gate import check_prefixes


def verify(root, prior, weighting=False):
    old_test = {
        h
        for p in prior.glob("3[23]*.json")
        for h in json.loads(p.read_text())["windows"]["test"]
    }
    rows, seen, digest = [], set(), None
    start = 3401 if weighting else 3301
    variant = "weighted" if weighting else "mined"
    for seed in range(start, start + 5):
        rec = json.loads((root / f"{seed}.json").read_text())
        assert rec["seed"] == seed
        digest = digest or rec["checkpoint"]
        assert rec["checkpoint"] == digest
        parts = rec["windows"]
        assert [len(parts[n]) for n in ("train", "validation", "test")] == [128, 12, 24]
        assert not any(set(a) & set(b) for a, b in combinations(parts.values(), 2))
        tests = set(parts["test"])
        row = dict(
            seed=seed,
            previous_test_overlap=len(tests & old_test),
            within_study_overlap=len(tests & seen),
        )
        seen.update(tests)
        arms = rec["results"]
        assert set(arms) == {"baseline", "uniform", variant}
        u, m = (arms[k]["fit"] for k in ("uniform", variant))
        assert u["draws"][:12] == m["draws"][:12]
        assert u["validation"][:5] == m["validation"][:5]
        selection = rec["selection"]
        first = [i for batch in u["draws"][:12] for i in batch]
        assert len(set(first)) == 24
        if weighting:
            assert u["draws"] == m["draws"]
            values = [
                selection[k]
                for k in ("teacher_margin", "student_rank", "token_weights")
            ]
            assert all(
                len(x) == 24 and all(len(block) == 16 for block in x) for x in values
            )
            flat = [[v for block in x for v in block] for x in values]
            for margin, rank, weight in zip(*flat, strict=True):
                assert margin >= 0 and 1 <= rank <= 50257
                assert weight == (3 if margin >= 1 and rank > 100 else 1)
            row["focused_positions"] = sum(value == 3 for value in flat[2])
        else:
            candidates, miss = (selection[k] for k in ("candidates", "misses"))
            assert len(candidates) == len(miss) == 104 and len(set(candidates)) == 104
            assert all(0 <= v <= 16 for v in miss)
            assert set(first) | set(candidates) == set(range(128))
            scores = dict(zip(candidates, miss, strict=True))
        choices = {}
        for name, arm in arms.items():
            if name != "baseline":
                fit = arm["fit"]
                assert fit["trainable_parameters"] == 393216 and len(fit["draws"]) == 24
                picked = [i for batch in fit["draws"][12:] for i in batch]
                assert len(picked) == len(set(picked)) == 24
                choices[name] = picked
                trace = fit["validation"]
                assert [x["step"] for x in trace] == list(range(0, 25, 3))
                best = max(
                    (x for x in trace if x["kl"] <= trace[0]["kl"]),
                    key=lambda r: (r["agreement"], -r["kl"], -r["step"]),
                )
                assert fit["selected"] == best["step"]
                row[f"{name}_selected"] = fit["selected"]
                if not weighting:
                    row[f"{name}_training_misses"] = mean(scores[i] for i in picked)
                row[f"{name}_seconds"] = fit["seconds"]
            assert (
                len(arm["ids"])
                == len(arm["rank"])
                == len(rec["teacher"])
                == len(rec["actual"])
                == 384
            )
            row[f"{name}_agreement"] = mean(
                a == b for a, b in zip(arm["ids"], rec["teacher"], strict=True)
            )
            row[f"{name}_accuracy"] = mean(
                a == b for a, b in zip(arm["ids"], rec["actual"], strict=True)
            )
            row[f"{name}_top100"] = mean(r <= 100 for r in arm["rank"])
            for key in ("kl", "nll"):
                row[f"{name}_{key}"] = arm[key]
            for group, cases in arm["generation"].items():
                values = []
                matches = 0
                for case, ref, baseline in zip(
                    cases,
                    rec["expected"][group],
                    arms["baseline"]["generation"][group],
                    strict=True,
                ):
                    check_prefixes(case["tokens"], ref, case["prefixes"])
                    assert case["cache_bytes"] == baseline["cache_bytes"]
                    values.extend(case["prefixes"])
                    matches += case["cache_matches"]
                row[f"{name}_{group}_prefix"] = mean(values)
                row[f"{name}_{group}_cache_matches"] = matches
        if weighting:
            assert not set(first) & set(choices["uniform"])
            assert all(0 <= i < 128 for i in first + choices["uniform"])
        else:
            assert set(choices["uniform"]) == set(candidates[:24])
            expected = sorted(candidates, key=scores.__getitem__, reverse=True)[:24]
            assert set(choices["mined"]) == set(expected)
            permutation = [candidates.index(i) for i in choices["uniform"]]
            assert choices["mined"] == [expected[i] for i in permutation]
            row["selection_overlap"] = len(
                set(choices["uniform"]) & set(choices["mined"])
            )
        cost_key = (
            "fork_preparation_seconds" if weighting else "mining_and_label_seconds"
        )
        row[cost_key] = rec["mining_and_label_seconds"]
        for key in ("agreement", "top100", "kl", "nll", "wiki_prefix", "hand_prefix"):
            row[f"{variant}_minus_uniform_{key}"] = (
                row[f"{variant}_{key}"] - row[f"uniform_{key}"]
            )
        rows.append(row)
    write_summary(root, "paired", rows)
    return rows


def plot(root, rows, weighting=False):
    variant = "weighted" if weighting else "mined"
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), layout="constrained")
    panels = (("agreement", "Teacher Top-1 (%)"), ("top100", "Teacher in Top-100 (%)"))
    for axis, (key, title) in zip(axes, panels, strict=True):
        for row in rows:
            values = [
                100 * row[f"{arm}_{key}"] for arm in ("baseline", "uniform", variant)
            ]
            axis.plot(range(3), values, "o-", alpha=0.7)
        axis.set(
            xticks=range(3),
            xticklabels=["Frozen", "Uniform", variant.title()],
            ylabel=title,
        )
        axis.grid(axis="y", alpha=0.25)
    fig.savefig(
        root / ("paired-weighting.png" if weighting else "paired-mining.png"), dpi=160
    )
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("--token-weighting", action="store_true")
    args = parser.parse_args()
    plot(
        args.root,
        verify(args.root, args.prior, args.token_weighting),
        args.token_weighting,
    )
