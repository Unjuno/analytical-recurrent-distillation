"""Audit aligned training targets and held-out trajectory/fidelity changes."""

import argparse
import json
import math
from itertools import combinations
from pathlib import Path
from statistics import mean

from .verify_gpt2_data import write_summary
from .verify_gpt2_generation_gate import check_prefixes


def verify(
    root,
    previous,
    fixed=False,
    latest=False,
    additional_previous=(),
    directional=False,
    coverage=False,
    multiple_rivals=False,
    full_middle=False,
    exposure=False,
):
    earlier = {
        h
        for directory in (previous, *additional_previous)
        for p in directory.glob(
            "3[456]*.json" if latest or directional or full_middle else "3[45]*.json"
        )
        for h in json.loads(p.read_text())["windows"]["test"]
    }
    if directional or full_middle:
        for directory in (previous, *additional_previous):
            for path in directory.glob(
                "3[789]*.json" if coverage or full_middle else "3[78]*.json"
            ):
                prior = json.loads(path.read_text())
                earlier.update(
                    prior["hashes"] if "hashes" in prior else prior["windows"]["test"]
                )
    if multiple_rivals or full_middle:
        for directory in (previous, *additional_previous):
            for path in directory.glob(
                "4[012]*.json"
                if exposure
                else "4[01]*.json"
                if full_middle
                else "40*.json"
            ):
                earlier.update(json.loads(path.read_text())["windows"]["test"])
    rows, seen, digest = [], set(), None
    start = (
        4301
        if exposure
        else 4201
        if full_middle
        else 4101
        if multiple_rivals
        else 4001
        if coverage
        else 3901
        if directional
        else 3701
        if latest
        else 3601
        if fixed
        else 3501
    )
    for seed in range(start, start + 5):
        rec = json.loads((root / f"{seed}.json").read_text())
        assert rec["seed"] == seed
        digest = digest or rec["checkpoint"]
        assert rec["checkpoint"] == digest
        assert rec["boundaries"] == [[2, 4], [3, 6], [4, 9], [5, 11]]
        assert len(rec["scales"]) == 4 and all(
            math.isfinite(x) and x > 0 for x in rec["scales"]
        )
        schedule = rec["schedule"]
        assert len(schedule) == 24 and all(len(batch) == 2 for batch in schedule)
        assert sorted(i for batch in schedule for i in batch) == list(range(48))
        parts = rec["windows"]
        assert [len(parts[n]) for n in ("train", "validation", "test")] == [
            144 if exposure else 48,
            12,
            24,
        ]
        assert not any(set(a) & set(b) for a, b in combinations(parts.values(), 2))
        tests = set(parts["test"])
        row = {
            "seed": seed,
            "prior_test_overlap": len(tests & earlier),
            "within_study_overlap": len(tests & seen),
        }
        window_indices = [
            index
            for index, window in enumerate(parts["test"])
            if window not in seen and (not full_middle or window not in earlier)
        ]
        seen.update(tests)
        arms = rec["results"]
        names = {"baseline", "output", "trajectory"}
        objectives = ["output", "trajectory"]
        if latest:
            objectives.append("latest")
            assert rec["supervision"] == {
                "output": [],
                "trajectory": [2, 3, 4, 5],
                "latest": [5],
            }
            assert row["prior_test_overlap"] == row["within_study_overlap"] == 0
            names.add("latest")
        if full_middle:
            objectives = ["adapter_step24", "full_low_step24", "full_high_step24"]
            if exposure:
                objectives = ["repeat_step72", "diverse_step72"]
                audit_exposure(rec, objectives)

            names = {"baseline", *objectives}
            row["unique_test_windows"] = len(window_indices)
            assert len({arms[name]["deployed_parameters"] for name in objectives}) == 1
        elif coverage:
            objectives = ["directional_step24", "distributed_step24"]
            if multiple_rivals:
                objectives = [
                    "output_step24",
                    "single_rival_step24",
                    "multi_rival_step24",
                ]
            names = {"baseline", *objectives}
            assert row["prior_test_overlap"] == 0
            row["unique_test_windows"] = len(window_indices)
            audit_projection(rec, row, multiple_rivals)
        elif directional:
            objectives = ["latest_step24", "directional_step24"]
            names = {"baseline", *objectives}
            assert row["prior_test_overlap"] == row["within_study_overlap"] == 0
            calibration = rec["calibration"]
            assert calibration["windows"] == 48
            assert all(math.isfinite(x) and x > 0 for x in calibration.values())
            assert math.isclose(
                calibration["anchor_projection_mse"]
                * calibration["projection_multiplier"],
                calibration["anchor_nmse"],
                rel_tol=2e-7,
            )
            row.update(calibration)
        elif fixed:
            names.update(f"{arm}_step24" for arm in objectives)
            for arm in objectives:
                selected = arms[arm]["fit"]
                terminal = arms[f"{arm}_step24"]["fit"]
                assert selected["validation"] == terminal["validation"]
                if selected["selected"] == 24:
                    assert arms[arm] == arms[f"{arm}_step24"]
        assert set(arms) == names
        for arm in objectives[1:]:
            assert (
                arms[objectives[0]]["fit"]["validation"][0]
                == arms[arm]["fit"]["validation"][0]
            )
        labels, actual = rec["teacher"], rec["actual"]
        scored_positions = (
            [
                16 * index + position
                for index in window_indices
                for position in range(16)
            ]
            if coverage or full_middle
            else range(384)
        )
        if coverage or full_middle:
            row["teacher_accuracy"] = mean(
                labels[i] == actual[i] for i in scored_positions
            )
        for name, arm in arms.items():
            assert (
                len(arm["ids"]) == len(arm["rank"]) == len(labels) == len(actual) == 384
            )
            if name != "baseline":
                fit = arm["fit"]
                trace = fit["validation"]
                if exposure:
                    assert fit["learning_rate"] == 1e-4
                    assert fit["trainable_parameters"] == 14175744
                    for region, size in (("common", 768), ("extra", 1536)):
                        matches = fit[f"{region}_terminal_train_matches"]
                        kl = fit[f"{region}_terminal_train_kl"]
                        assert 0 <= matches <= size and math.isfinite(kl) and kl >= 0
                        row[f"{name}_{region}_agreement"] = matches / size
                        row[f"{name}_{region}_kl"] = kl
                    for item in trace:
                        row[f"{name}_validation_agreement_s{item['step']}"] = (
                            item["agreement"] / 192
                        )
                        row[f"{name}_validation_kl_s{item['step']}"] = item["kl"]
                    row[f"{name}_validation_agreement"] = trace[-1]["agreement"] / 192
                    row[f"{name}_validation_kl"] = trace[-1]["kl"]
                    row[f"{name}_trainable"] = fit["trainable_parameters"]
                    row[f"{name}_deployed"] = arm["deployed_parameters"]
                elif full_middle:
                    rates = {
                        "adapter_step24": 0.001,
                        "full_low_step24": 3e-5,
                        "full_high_step24": 1e-4,
                    }
                    assert fit["learning_rate"] == rates[name]
                    assert fit["trainable_parameters"] == (
                        393216 if name.startswith("adapter") else 14175744
                    )
                    assert 0 <= fit["terminal_train_matches"] <= 768
                    assert (
                        math.isfinite(fit["terminal_train_kl"])
                        and fit["terminal_train_kl"] >= 0
                    )
                    row[f"{name}_train_agreement"] = fit["terminal_train_matches"] / 768
                    row[f"{name}_train_kl"] = fit["terminal_train_kl"]
                    row[f"{name}_validation_agreement"] = trace[-1]["agreement"] / 192
                    row[f"{name}_validation_kl"] = trace[-1]["kl"]
                    row[f"{name}_trainable"] = fit["trainable_parameters"]
                    row[f"{name}_deployed"] = arm["deployed_parameters"]
                else:
                    assert fit["trainable_parameters"] == 393216
                terminal = 72 if exposure else 24
                interval = 6 if exposure else 3
                assert [x["step"] for x in trace] == list(
                    range(0, terminal + 1, interval)
                )
                eligible = [x for x in trace if x["kl"] <= trace[0]["kl"]]
                chosen = (
                    terminal
                    if name.endswith(f"_step{terminal}")
                    else max(
                        eligible, key=lambda r: (r["agreement"], -r["kl"], -r["step"])
                    )["step"]
                )
                assert fit["selected"] == chosen
                if fixed:
                    row[f"{name}_validation_kl_delta"] = (
                        next(x["kl"] for x in trace if x["step"] == chosen)
                        - trace[0]["kl"]
                    )
                row[f"{name}_selected"] = fit["selected"]
                row[f"{name}_seconds"] = fit["seconds"]
            row[f"{name}_agreement"] = mean(
                arm["ids"][i] == labels[i] for i in scored_positions
            )
            if directional or full_middle:
                last = mean(
                    a == b
                    for a, b in zip(arm["ids"][15::16], labels[15::16], strict=True)
                )
                assert math.isclose(last, arm["last_token_agreement"], abs_tol=1e-7)
                row[f"{name}_last_token_agreement"] = last
            if coverage or full_middle:
                row[f"{name}_full_window_agreement"] = mean(
                    a == b for a, b in zip(arm["ids"], labels, strict=True)
                )
                row[f"{name}_last_token_agreement"] = mean(
                    arm["ids"][16 * i + 15] == labels[16 * i + 15]
                    for i in window_indices
                )
            row[f"{name}_accuracy"] = mean(
                arm["ids"][i] == actual[i] for i in scored_positions
            )
            row[f"{name}_top100"] = mean(
                arm["rank"][i] <= 100 for i in scored_positions
            )
            for k in ("kl", "nll", "hidden_mse"):
                row[f"{name}_{k}"] = arm[k]
            errors = arm["trajectory_nmse"]
            assert len(errors) == 4 and all(math.isfinite(x) and x >= 0 for x in errors)
            row[f"{name}_trajectory_nmse"] = mean(errors)
            for (student, _), value in zip(rec["boundaries"], errors, strict=True):
                row[f"{name}_call{student}_nmse"] = value
            for group, cases in arm["generation"].items():
                values = []
                cache = 0
                for item, ref, base in zip(
                    cases,
                    rec["expected"][group],
                    arms["baseline"]["generation"][group],
                    strict=True,
                ):
                    check_prefixes(item["tokens"], ref, item["prefixes"])
                    assert item["cache_bytes"] == base["cache_bytes"]
                    values.extend(item["prefixes"])
                    cache += item["cache_matches"]
                row[f"{name}_{group}_prefix"] = mean(values)
                row[f"{name}_{group}_cache_matches"] = cache
        if coverage and not multiple_rivals:
            row["distributed_minus_directional_full_window_agreement"] = (
                row["distributed_step24_full_window_agreement"]
                - row["directional_step24_full_window_agreement"]
            )
        if exposure:
            for metric in (
                "agreement",
                "full_window_agreement",
                "last_token_agreement",
                "accuracy",
                "top100",
                "kl",
                "nll",
                "call5_nmse",
                "wiki_prefix",
                "hand_prefix",
                "common_agreement",
                "extra_agreement",
                "common_kl",
                "extra_kl",
                "validation_agreement",
                "validation_kl",
            ):
                row[f"diverse_minus_repeat_{metric}"] = (
                    row[f"diverse_step72_{metric}"] - row[f"repeat_step72_{metric}"]
                )
        elif full_middle:
            for arm, comparator in (
                ("full_low", "adapter"),
                ("full_high", "adapter"),
                ("full_high", "full_low"),
            ):
                for metric in (
                    "agreement",
                    "full_window_agreement",
                    "last_token_agreement",
                    "accuracy",
                    "top100",
                    "kl",
                    "nll",
                    "call5_nmse",
                    "wiki_prefix",
                    "hand_prefix",
                    "train_agreement",
                    "train_kl",
                    "validation_agreement",
                    "validation_kl",
                ):
                    row[f"{arm}_minus_{comparator}_{metric}"] = (
                        row[f"{arm}_step24_{metric}"]
                        - row[f"{comparator}_step24_{metric}"]
                    )
        elif directional:
            for metric in (
                "agreement",
                "last_token_agreement",
                "accuracy",
                "top100",
                "kl",
                "nll",
                "call5_nmse",
                "wiki_prefix",
                "hand_prefix",
            ):
                comparisons = (
                    (
                        ("multi_rival", "single_rival"),
                        ("multi_rival", "output"),
                        ("single_rival", "output"),
                    )
                    if multiple_rivals
                    else (("distributed", "directional"),)
                    if coverage
                    else (("directional", "latest"),)
                )
                for left, right in comparisons:
                    row[f"{left}_minus_{right}_{metric}"] = (
                        row[f"{left}_step24_{metric}"] - row[f"{right}_step24_{metric}"]
                    )
            if multiple_rivals:
                for left, right in comparisons:
                    row[f"{left}_minus_{right}_full_window_agreement"] = (
                        row[f"{left}_step24_full_window_agreement"]
                        - row[f"{right}_step24_full_window_agreement"]
                    )
        else:
            for key in (
                "agreement",
                "top100",
                "kl",
                "nll",
                "trajectory_nmse",
                "wiki_prefix",
                "hand_prefix",
            ):
                row[f"trajectory_minus_output_{key}"] = (
                    row[f"trajectory_{key}"] - row[f"output_{key}"]
                )
                if fixed:
                    gap = row[f"trajectory_step24_{key}"] - row[f"output_step24_{key}"]
                    row[f"fixed_trajectory_minus_output_{key}"] = gap
                    row[f"selected_minus_fixed_effect_{key}"] = (
                        row[f"trajectory_minus_output_{key}"] - gap
                    )
        if latest:
            for metric in (
                "agreement",
                "accuracy",
                "top100",
                "kl",
                "nll",
                "trajectory_nmse",
                "call5_nmse",
                "wiki_prefix",
                "hand_prefix",
            ):
                for comparator in ("output", "trajectory"):
                    row[f"fixed_latest_minus_{comparator}_{metric}"] = (
                        row[f"latest_step24_{metric}"]
                        - row[f"{comparator}_step24_{metric}"]
                    )
        rows.append(row)
    write_summary(root, "paired", rows)
    return rows


def audit_exposure(rec, objectives):
    assert len(set(rec["windows"]["train"])) == 144
    schedules = rec["exposure_schedules"]
    assert set(schedules) == {"repeat", "diverse"}
    for schedule in schedules.values():
        assert len(schedule) == 72 and all(len(batch) == 2 for batch in schedule)
        assert schedule[:24] == rec["schedule"]
    for start in (0, 24, 48):
        assert sorted(
            i for batch in schedules["repeat"][start : start + 24] for i in batch
        ) == list(range(48))
    assert sorted(i for batch in schedules["diverse"] for i in batch) == list(
        range(144)
    )
    traces = [rec["results"][name]["fit"]["validation"] for name in objectives]
    assert traces[0][:5] == traces[1][:5]


def audit_projection(rec, row, multiple_rivals=False):
    info = rec["calibration"]
    assert info["positions"] == [3, 7, 11, 15]
    rivals = info.get("rivals_per_position", 1)
    assert rivals == (4 if multiple_rivals else 1)
    train_projection = info["train_projection"]
    control = (
        mean(train_projection[::rivals]) if multiple_rivals else train_projection[-1]
    )
    for projected, multiplier in zip(
        (control, mean(train_projection)),
        info["multipliers"],
        strict=True,
    ):
        assert math.isclose(projected * multiplier, info["train_mse"], rel_tol=2e-7)
    for key in ("train_seconds", "validation_seconds"):
        assert math.isfinite(info[key]) and info[key] > 0
        row[f"calibration_{key}"] = info[key]
    arms = (
        {"output", "single_rival", "multi_rival"}
        if multiple_rivals
        else {"directional", "distributed"}
    )
    assert set(rec["projection_learning"]) == arms
    for arm, trace in rec["projection_learning"].items():
        assert [x["step"] for x in trace] == [0, 12, 24]
        for split in ("train", "validation"):
            anchor = info[f"{split}_projection"]
            assert len(anchor) == 4 * rivals and all(
                math.isfinite(x) and x > 0 for x in anchor
            )
            for sample in trace:
                values = sample[split]
                assert len(values) == 4 * rivals and all(
                    math.isfinite(x) and x >= 0 for x in values
                )
                if sample["step"] == 0:
                    for estimate, reference in zip(values, anchor, strict=True):
                        assert math.isclose(estimate, reference, rel_tol=1e-5)
                step = sample["step"]
                row[f"{arm}_{split}_last_s{step}"] = values[-1] / anchor[-1]
                row[f"{arm}_{split}_mean_s{step}"] = mean(values) / mean(anchor)
                if multiple_rivals:
                    row[f"{arm}_{split}_first_rival_s{step}"] = mean(
                        values[::rivals]
                    ) / mean(anchor[::rivals])
                    extra = [i for i in range(len(anchor)) if i % rivals]
                    row[f"{arm}_{split}_other_rivals_s{step}"] = mean(
                        values[i] for i in extra
                    ) / mean(anchor[i] for i in extra)
                else:
                    for i, position in enumerate(info["positions"]):
                        row[f"{arm}_{split}_p{position}_s{step}"] = (
                            values[i] / anchor[i]
                        )
    if multiple_rivals:
        for split in ("train", "validation"):
            for metric in ("first_rival", "other_rivals", "mean"):
                for left, right in (
                    ("multi_rival", "single_rival"),
                    ("multi_rival", "output"),
                    ("single_rival", "output"),
                ):
                    row[f"{left}_minus_{right}_{split}_{metric}_s24"] = (
                        row[f"{left}_{split}_{metric}_s24"]
                        - row[f"{right}_{split}_{metric}_s24"]
                    )


def plot_projection(root, rows, multiple_rivals=False):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), layout="constrained")
    steps = (0, 12, 24)
    metrics = ("first_rival", "other_rivals") if multiple_rivals else ("last", "mean")
    labels = (
        ("First rival", "Other rivals")
        if multiple_rivals
        else ("Last-position projection", "Four-position mean")
    )
    arms = (
        (
            ("output", "Output"),
            ("single_rival", "One rival"),
            ("multi_rival", "Four rivals"),
        )
        if multiple_rivals
        else (("directional", "Last only"), ("distributed", "Four positions"))
    )
    for ax, metric, title in zip(axes, metrics, labels, strict=True):
        for arm, label in arms:
            for split, line in (("train", "-"), ("validation", "--")):
                values = [
                    mean(row[f"{arm}_{split}_{metric}_s{s}"] for row in rows)
                    for s in steps
                ]
                ax.plot(steps, values, "o" + line, label=f"{label}, {split}")
        ax.set(
            xlabel="Optimizer update",
            ylabel="Projection error / frozen anchor",
            title=title,
        )
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(root / "projection-learning.png", dpi=160)
    plt.close(fig)


def plot_capacity(root, rows):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        1, 3, figsize=(9.5, 3.5), layout="constrained", sharey=True
    )
    labels = ("Train", "Validation", "Test")
    for ax, name, title in zip(
        axes,
        ("adapter", "full_low", "full_high"),
        ("Rank 16", "Full, 0.00003", "Full, 0.0001"),
        strict=True,
    ):
        for row in rows:
            ax.plot(
                labels,
                [
                    100 * row[f"{name}_step24_{metric}"]
                    for metric in (
                        "train_agreement",
                        "validation_agreement",
                        "agreement",
                    )
                ],
                "o-",
                alpha=0.65,
            )
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Teacher Top-1 (%)")
    fig.savefig(root / "capacity-transfer.png", dpi=160)
    plt.close(fig)


def plot_exposure(root, rows):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.5), layout="constrained")
    steps = tuple(range(0, 73, 6))
    for arm, label in (("repeat", "48 windows"), ("diverse", "144 windows")):
        for ax, metric, scale, ylabel in (
            (axes[0], "agreement", 100, "Validation teacher Top-1 (%)"),
            (axes[1], "kl", 1, "Validation teacher KL (nats/token)"),
        ):
            curve = [
                scale
                * mean(row[f"{arm}_step72_validation_{metric}_s{step}"] for row in rows)
                for step in steps
            ]
            ax.plot(steps, curve, "o-", label=label)
            ax.set(xlabel="Optimizer update", ylabel=ylabel)
    for ax in axes:
        ax.axvline(24, color="gray", linestyle=":", linewidth=1)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False)
    fig.savefig(root / "exposure-validation.png", dpi=160)
    plt.close(fig)


def plot(
    root,
    rows,
    fixed=False,
    latest=False,
    directional=False,
    coverage=False,
    multiple_rivals=False,
    full_middle=False,
    exposure=False,
):
    suffix = "_step24" if fixed else ""
    import matplotlib.pyplot as plt

    calls = (2, 3, 4, 5)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), layout="constrained")
    series = [
        ("baseline", "Frozen"),
        (f"output{suffix}", "Output"),
        (f"trajectory{suffix}", "Trajectory"),
    ]
    if latest:
        series.append(("latest_step24", "Latest only"))
    if directional:
        series = [
            ("baseline", "Frozen"),
            ("latest_step24", "MSE"),
            ("directional_step24", "Directional"),
        ]
    if coverage:
        series = [
            ("baseline", "Frozen"),
            ("directional_step24", "Last only"),
            ("distributed_step24", "Four positions"),
        ]
        plot_projection(root, rows, multiple_rivals)
    if multiple_rivals:
        series = [
            ("baseline", "Frozen"),
            ("output_step24", "Output"),
            ("single_rival_step24", "One rival"),
            ("multi_rival_step24", "Four rivals"),
        ]
    if exposure:
        plot_exposure(root, rows)
        series = [
            ("baseline", "Frozen"),
            ("repeat_step72", "48 windows"),
            ("diverse_step72", "144 windows"),
        ]
    elif full_middle:
        plot_capacity(root, rows)
        series = [
            ("baseline", "Frozen"),
            ("adapter_step24", "Rank 16"),
            ("full_low_step24", "Full low LR"),
            ("full_high_step24", "Full high LR"),
        ]
    positions = range(len(series))
    for name, label in series:
        axes[0].plot(
            calls,
            [mean(row[f"{name}_call{i}_nmse"] for row in rows) for i in calls],
            "o-",
            label=label,
        )
    axes[0].set(xticks=calls, xlabel="Student call", ylabel="Normalized state MSE")
    axes[0].legend(frameon=False)
    for row in rows:
        axes[1].plot(
            positions,
            [100 * row[f"{name}_agreement"] for name, _ in series],
            "o-",
            alpha=0.7,
        )
    axes[1].set(
        xticks=positions,
        xticklabels=[label for _, label in series],
        ylabel="Teacher Top-1 (%)",
    )
    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
    fig.savefig(root / "trajectory.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("--fixed-step", action="store_true")
    parser.add_argument("--latest-boundary", action="store_true")
    parser.add_argument("--additional-previous", type=Path, action="append", default=[])
    parser.add_argument("--directional", action="store_true")
    parser.add_argument("--coverage", action="store_true")
    parser.add_argument("--multiple-rivals", action="store_true")
    parser.add_argument("--full-middle", action="store_true")
    parser.add_argument("--exposure", action="store_true")
    args = parser.parse_args()
    if args.exposure:
        args.full_middle = True
    if args.full_middle and (
        not args.fixed_step
        or any(
            (
                args.directional,
                args.coverage,
                args.latest_boundary,
                args.multiple_rivals,
            )
        )
    ):
        parser.error("--full-middle requires --fixed-step alone")
    if args.multiple_rivals:
        args.coverage = True
    if args.coverage:
        args.directional = True
    if args.directional and (not args.fixed_step or args.latest_boundary):
        parser.error("--directional requires --fixed-step alone")
    if args.latest_boundary and not args.fixed_step:
        parser.error("--latest-boundary requires --fixed-step")
    rows = verify(
        args.root,
        args.previous,
        args.fixed_step,
        args.latest_boundary,
        args.additional_previous,
        args.directional,
        args.coverage,
        args.multiple_rivals,
        args.full_middle,
        args.exposure,
    )
    plot(
        args.root,
        rows,
        args.fixed_step,
        args.latest_boundary,
        args.directional,
        args.coverage,
        args.multiple_rivals,
        args.full_middle,
        args.exposure,
    )
