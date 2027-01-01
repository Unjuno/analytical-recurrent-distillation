"""Audit token decisions and summarize margin and candidate-set diagnostics."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import median

from .verify_gpt2_data import write_summary


def matches(r):
    return r["teacher_id"] == r["student_id"]


def margin_bin(value):
    return sum(value >= threshold for threshold in (0.25, 1.0, 2.0))


def rank_bin(value):
    return sum(value > threshold for threshold in (1, 5, 20, 100))


def verify(root, fits):
    summary, cross = [], Counter()
    previous_hashes = set()
    for seed in range(2101, 2106):
        data = json.loads((root / f"{seed}.json").read_text())
        fit = (fits / f"{seed - 100}.json").read_bytes()
        source = json.loads(fit)
        assert data["seed"] == seed and data["fitted_seed"] == source["seed"]
        assert data["checkpoint"] == source["checkpoint"]
        assert data["fit_sha256"] == hashlib.sha256(fit).hexdigest()
        hashes = set(data["window_hashes"])
        assert len(data["window_hashes"]) == 24
        overlap = len(previous_hashes & hashes)
        previous_hashes.update(hashes)
        row = dict(
            seed=seed,
            repeated_windows=len(data["window_hashes"]) - len(hashes) + overlap,
        )
        arms = {}
        for arm in ("baseline", "modulated"):
            trials = sorted(
                (r for r in data["decisions"] if r["model"] == arm),
                key=lambda r: (r["window"], r["position"]),
            )
            assert [(r["window"], r["position"]) for r in trials] == [
                (w, p) for w in range(24) for p in range(16)
            ]
            arms[arm] = trials
            for r in trials:
                assert r["teacher_margin"] >= 0 and r["centered_linf"] >= 0
                assert r["student_target_ties"] >= 1 and r["student_target_rank"] >= 1
                assert (
                    matches(r) or r["teacher_margin"] <= 2 * r["centered_linf"] + 2e-5
                )
                assert (r["student_gap"] == 0) == (r["student_target_rank"] == 1)
                assert not matches(r) or r["student_gap"] == 0
                assert (
                    matches(r) or r["student_gap"] > 0 or r["student_target_ties"] > 1
                )
                cross[
                    arm,
                    margin_bin(r["teacher_margin"]),
                    rank_bin(r["student_target_rank"]),
                    matches(r),
                ] += 1
            wrong = [r for r in trials if not matches(r)]
            row[f"{arm}_agreement"] = 1 - len(wrong) / len(trials)
            for k in (5, 20, 100):
                row[f"{arm}_teacher_in_top{k}"] = sum(
                    r["student_target_rank"] <= k for r in trials
                ) / len(trials)
            row[f"{arm}_wrong_rank_gt20"] = sum(
                r["student_target_rank"] > 20 for r in wrong
            ) / len(wrong)
            row[f"{arm}_wrong_margin_ge2"] = sum(
                r["teacher_margin"] >= 2 for r in wrong
            ) / len(wrong)
            row[f"{arm}_wrong_gap_le1"] = sum(
                r["student_gap"] <= 1 for r in wrong
            ) / len(wrong)
            row[f"{arm}_wrong_median_rank"] = median(
                r["student_target_rank"] for r in wrong
            )
            row[f"{arm}_wrong_median_gap"] = median(r["student_gap"] for r in wrong)
            row[f"{arm}_certified"] = sum(
                r["teacher_margin"] > 2 * r["centered_linf"] + 2e-5 for r in trials
            ) / len(trials)
        for a, b in zip(arms["baseline"], arms["modulated"], strict=True):
            assert (
                a["teacher_id"] == b["teacher_id"]
                and a["teacher_margin"] == b["teacher_margin"]
            )
        for key in (
            "agreement",
            "teacher_in_top5",
            "teacher_in_top20",
            "teacher_in_top100",
        ):
            row[f"delta_{key}"] = row[f"modulated_{key}"] - row[f"baseline_{key}"]
        summary.append(row)
    write_summary(root, "paired", summary)
    with (root / "margin-rank.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["model", "margin_bin", "rank_bin", "matched", "count"])
        margins = ("[0,.25)", "[.25,1)", "[1,2)", "[2,inf)")
        ranks = ("1", "2–5", "6–20", "21–100", ">100")
        for (model, margin, rank, matched), count in sorted(cross.items()):
            writer.writerow([model, margins[margin], ranks[rank], matched, count])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("fits", type=Path)
    args = parser.parse_args()
    verify(args.root, args.fits)
