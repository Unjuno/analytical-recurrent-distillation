"""Add aligned intermediate supervision to global shared-middle GPT-2 training."""

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path
from time import perf_counter

import torch as t
from torch.nn import functional as F
from transformers import AutoTokenizer, GPT2LMHeadModel

from .gpt2_distill import attach_adapters, fold_adapters, windows
from .gpt2_generation_gate import generate
from .gpt2_matched_routing import load_student
from .gpt2_pilot import PROMPTS, anchored_six_boundaries
from .gpt2_state_probes import compare
from .gpt2_suffix_sensitivity import suffix, suffix_hidden
from .gpt2_update_placement import fit_budgets, generate_cases, restore

STUDENT_BOUNDARIES = (2, 3, 4, 5)
TEACHER_BOUNDARIES = anchored_six_boundaries(5)[1:]


def state_errors(states, targets, scales):
    return [
        F.mse_loss(x, y) / s for x, y, s in zip(states, targets, scales, strict=True)
    ]


@t.no_grad()
def reference(teacher, tokens):
    logits, layers, final = [], [], []
    for batch in tokens.split(4):
        out = teacher(batch[:, :-1], output_hidden_states=True, use_cache=False)
        logits.append(out.logits)
        layers.append([out.hidden_states[j] for j in TEACHER_BOUNDARIES])
        final.append(out.hidden_states[-1])
    aligned = [t.cat(x) for x in zip(*layers, strict=True)]
    return t.cat(logits), aligned, t.cat(final)


COVERAGE_POSITIONS = (3, 7, 11, 15)
FULL_MIDDLE_RATES = {"adapter": 0.001, "full_low": 3e-5, "full_high": 1e-4}


def projected_errors(error, directions):
    return (error[:, None] * directions).sum(dim=(-2, -1)).square()


def coverage_directions(model, tokens, reference_logits, targets, scale, rivals=1):
    started = perf_counter()
    directions, mse, projections = [], [], []
    for batch, reference, target in zip(
        tokens.split(4), reference_logits.split(4), targets.split(4), strict=True
    ):
        with t.no_grad():
            original = model(batch[:, :-1], output_hidden_states=True, use_cache=False)
            point = original.hidden_states[5].detach().requires_grad_(True)
            winner = reference[:, COVERAGE_POSITIONS, :].argmax(-1)
            rank = original.logits[:, COVERAGE_POSITIONS, :].topk(rivals + 1).indices
            order = (rank == winner[..., None]).to(t.int64).argsort(dim=-1, stable=True)
            rival = rank.gather(-1, order[..., :rivals])
            assert not (rival == winner[..., None]).any()
        if rivals == 1:
            logits = suffix(model, point)
            t.testing.assert_close(logits, original.logits, atol=4e-4, rtol=5e-5)
            pair = logits[:, COVERAGE_POSITIONS, :].gather(
                -1, t.cat((winner[..., None], rival), dim=-1)
            )
            margins = pair[..., :1] - pair[..., 1:]
        else:
            hidden = suffix_hidden(model, point)
            with t.no_grad():
                replay = model.lm_head(hidden)
                t.testing.assert_close(replay, original.logits, atol=4e-4, rtol=5e-5)
                weight = model.lm_head.weight
                readout = weight[winner][:, :, None] - weight[rival]
                chosen = replay[:, COVERAGE_POSITIONS, :]
                reference_margin = chosen.gather(-1, winner[..., None]) - chosen.gather(
                    -1, rival
                )
            margins = (hidden[:, COVERAGE_POSITIONS, None, :] * readout).sum(-1)
            t.testing.assert_close(margins, reference_margin, atol=4e-4, rtol=5e-5)
        gradients = []
        for k, position in enumerate(COVERAGE_POSITIONS):
            for j in range(rivals):
                gradient = t.autograd.grad(
                    margins[:, k, j].sum(),
                    point,
                    retain_graph=(k, j) != (len(COVERAGE_POSITIONS) - 1, rivals - 1),
                )[0]
                assert not gradient[:, position + 1 :].count_nonzero()
                gradients.append(
                    F.normalize(gradient.flatten(1), dim=1).reshape_as(gradient)
                )
        basis = t.stack(gradients, dim=1)
        error = point.detach() - target
        directions.append(basis)
        mse.append(error.square().mean(dim=(1, 2)) / scale)
        projections.append(projected_errors(error, basis))
    return (
        t.cat(directions),
        t.cat(mse).mean(),
        t.cat(projections).mean(0),
        perf_counter() - started,
    )


def training_directions(model, tokens, reference_logits, targets, scale):
    started = perf_counter()
    directions, initial_mse, initial_projection = [], [], []
    for batch, reference, target in zip(
        tokens.split(4), reference_logits.split(4), targets.split(4), strict=True
    ):
        with t.no_grad():
            original = model(batch[:, :-1], output_hidden_states=True, use_cache=False)
            point = original.hidden_states[5].detach().requires_grad_(True)
            winner = reference[:, -1].argmax(-1)
            top = original.logits[:, -1].topk(2).indices
            rival = t.where(top[:, 0] == winner, top[:, 1], top[:, 0])
        logits = suffix(model, point)
        t.testing.assert_close(logits, original.logits, atol=4e-4, rtol=5e-5)
        pair = logits[:, -1].gather(-1, t.stack((winner, rival), dim=-1))
        gradient = t.autograd.grad((pair[:, 0] - pair[:, 1]).sum(), point)[0]
        direction = F.normalize(gradient.flatten(1), dim=1).reshape_as(gradient)
        error = point.detach() - target
        directions.append(direction)
        initial_projection.append((error * direction).sum(dim=(1, 2)).square())
        initial_mse.append(error.square().mean(dim=(1, 2)) / scale)
    mse = t.cat(initial_mse).mean()
    projected = t.cat(initial_projection).mean()
    assert t.isfinite(projected) and projected > 0
    return (
        t.cat(directions),
        mse / projected,
        {
            "windows": len(tokens),
            "anchor_nmse": float(mse),
            "anchor_projection_mse": float(projected),
            "projection_multiplier": float(mse / projected),
            "seconds": perf_counter() - started,
        },
    )


def run(
    source,
    corpus,
    weights,
    output,
    seed,
    fixed_step=False,
    latest_boundary=False,
    directional=False,
    coverage=False,
    multiple_rivals=False,
    full_middle=False,
    exposure=False,
):
    tok = AutoTokenizer.from_pretrained(source, local_files_only=True)
    teacher = (
        GPT2LMHeadModel.from_pretrained(
            source, local_files_only=True, attn_implementation="eager"
        )
        .eval()
        .requires_grad_(False)
    )
    train_windows = 144 if exposure else 48
    data = {
        name: windows(corpus, tok, name, seed + i * 10000, n)
        for i, (name, n) in enumerate(
            (("train", train_windows), ("validation", 12), ("test", 24))
        )
    }
    hashes = {
        name: [hashlib.sha256(row.numpy().tobytes()).hexdigest() for row in batch]
        for name, batch in data.items()
    }
    assert not any(set(a) & set(b) for a, b in combinations(hashes.values(), 2))
    if exposure:
        assert len(set(hashes["train"])) == train_windows
    train_ref, train_aligned, _ = reference(teacher, data["train"])
    with t.no_grad():
        val_ref = teacher(data["validation"][:, :-1], use_cache=False).logits
    if coverage:
        val_ref, val_aligned, _ = reference(teacher, data["validation"])
    test_ref, test_aligned, final = reference(teacher, data["test"])
    scales = [layer.square().mean().clamp_min(1e-8) for layer in train_aligned]
    rng = t.Generator().manual_seed(seed)
    schedule = list(t.randperm(48, generator=rng).split(2))
    if exposure:
        schedules = {
            "repeat": schedule
            + [
                batch
                for _ in range(2)
                for batch in t.randperm(48, generator=rng).split(2)
            ],
            "diverse": schedule
            + list(
                (
                    48
                    + t.randperm(96, generator=t.Generator().manual_seed(seed + 9000))
                ).split(2)
            ),
        }
    groups = {
        "wiki": [data["test"][:, :8]],
        "hand": [tok(g[0], return_tensors="pt").input_ids for g in PROMPTS],
    }
    actual = data["test"][:, 1:].flatten()
    expected = {
        k: [generate(teacher, p)["tokens"] for p in prompts]
        for k, prompts in groups.items()
    }
    del teacher

    def evaluate(model):
        with t.inference_mode():
            out = model(
                data["test"][:, :-1], use_cache=False, output_hidden_states=True
            )
            result = compare(
                out.logits.flatten(0, 1),
                test_ref.flatten(0, 1),
                actual,
                out.hidden_states[-1].flatten(0, 1),
                final.flatten(0, 1),
            )
            result["trajectory_nmse"] = [
                float(x)
                for x in state_errors(
                    [out.hidden_states[j] for j in STUDENT_BOUNDARIES],
                    test_aligned,
                    scales,
                )
            ]
            if directional or full_middle:
                result["last_token_agreement"] = float(
                    (out.logits[:, -1].argmax(-1) == test_ref[:, -1].argmax(-1))
                    .float()
                    .mean()
                )
            result["generation"] = generate_cases(model, groups, expected)
            return result

    base = load_student(source, weights).requires_grad_(False)
    results = {"baseline": evaluate(base)}
    results["baseline"]["fit"] = None
    if coverage:
        rival_count = 4 if multiple_rivals else 1
        train_basis, anchor_mse, train_projection, train_seconds = coverage_directions(
            base, data["train"], train_ref, train_aligned[-1], scales[-1], rival_count
        )
        val_basis, _, val_projection, val_seconds = coverage_directions(
            base, data["validation"], val_ref, val_aligned[-1], scales[-1], rival_count
        )
        assert (train_projection > 0).all() and (val_projection > 0).all()
        multipliers = anchor_mse / t.stack(
            (train_projection[-1], train_projection.mean())
        )
        if multiple_rivals:
            multipliers = anchor_mse / t.stack(
                (train_projection[::rival_count].mean(), train_projection.mean())
            )
        learning = {}
        calibration = {
            "positions": list(COVERAGE_POSITIONS),
            "train_mse": float(anchor_mse),
            "train_projection": train_projection.tolist(),
            "validation_projection": val_projection.tolist(),
            "multipliers": multipliers.tolist(),
            "train_seconds": train_seconds,
            "validation_seconds": val_seconds,
        }
        if multiple_rivals:
            calibration["rivals_per_position"] = rival_count
    elif directional:
        directions, multiplier, calibration = training_directions(
            base, data["train"], train_ref, train_aligned[-1], scales[-1]
        )
    del base
    objectives = {"output": (), "trajectory": tuple(range(len(scales)))}
    if latest_boundary:
        objectives["latest"] = (len(scales) - 1,)
        assert fixed_step

    if directional:
        objectives = {"latest": (3,), "directional": (3,)}

    if coverage:
        objectives = {"directional": (3,), "distributed": (3,)}

    if multiple_rivals:
        objectives = {"output": (), "single_rival": (3,), "multi_rival": (3,)}

    if full_middle:
        objectives = {arm: () for arm in FULL_MIDDLE_RATES}

    if exposure:
        objectives = {"repeat": (), "diverse": ()}

    def configure(model, full_weights):
        blocks = model.transformer.h
        if full_weights:
            for index in (1, 3):
                blocks[index].requires_grad_(True)
            return []
        return attach_adapters(blocks[1:3], True, rank=16) + attach_adapters(
            blocks[3:5], True, rank=16
        )

    def fit_arm(arm, supervised):
        model = load_student(source, weights).requires_grad_(False)
        full_weights = full_middle and arm != "adapter"
        t.manual_seed(seed + 5000)
        configure(model, full_weights)
        params = [p for p in model.parameters() if p.requires_grad]
        captured = None

        def predict(part, idx):
            nonlocal captured
            capture = bool(supervised) and part == "train"
            out = model(
                data[part][idx, :-1], use_cache=False, output_hidden_states=capture
            )
            captured = out.hidden_states
            return out.logits

        def auxiliary(ix):
            if coverage:
                error = captured[5] - train_aligned[-1][ix]
                values = projected_errors(error, train_basis[ix])
                if arm == "single_rival":
                    return 0.25 * multipliers[0] * values[:, ::rival_count].mean()
                if arm == "directional":
                    return 0.25 * multipliers[0] * values[:, -1].mean()
                return 0.25 * multipliers[1] * values.mean()
            if arm == "directional":
                error = captured[5] - train_aligned[-1][ix]
                return (
                    0.25
                    * multiplier
                    * (error * directions[ix]).sum(dim=(1, 2)).square().mean()
                )
            return (
                0.25
                * t.stack(
                    state_errors(
                        [captured[STUDENT_BOUNDARIES[i]] for i in supervised],
                        [train_aligned[i][ix] for i in supervised],
                        [scales[i] for i in supervised],
                    )
                ).mean()
            )

        @t.no_grad()
        def audit(step):
            if step not in (0, 12, 24):
                return
            row = {"step": step}
            for part, basis, targets in (
                ("train", train_basis, train_aligned[-1]),
                ("validation", val_basis, val_aligned[-1]),
            ):
                losses = []
                for batch, directions_batch, target in zip(
                    data[part].split(4), basis.split(4), targets.split(4), strict=True
                ):
                    states = model(
                        batch[:, :-1], output_hidden_states=True, use_cache=False
                    ).hidden_states[5]
                    losses.append(projected_errors(states - target, directions_batch))
                row[part] = t.cat(losses).mean(0).tolist()
            learning[arm].append(row)

        if coverage:
            learning[arm] = []
        arm_schedule = schedules[arm] if exposure else schedule
        terminal_step = len(arm_schedule)
        rate = 1e-4 if exposure else FULL_MIDDLE_RATES[arm] if full_middle else 0.001
        report, values = fit_budgets(
            predict,
            params,
            train_ref,
            val_ref,
            arm_schedule,
            (terminal_step,),
            auxiliary_loss=auxiliary if supervised else None,
            on_step=audit if coverage else None,
            learning_rate=rate,
            validation_interval=6 if exposure else 3,
        )[terminal_step]
        if coverage:
            audit(24)
        if full_middle:
            report["learning_rate"] = rate
            regions = {"common": t.arange(48)}
            if exposure:
                regions["extra"] = t.arange(48, train_windows)
            with t.no_grad():
                for region, indices in regions.items():
                    counts, divergences = [], []
                    for idx in indices.split(4):
                        logp = predict("train", idx).log_softmax(-1)
                        target = train_ref[idx]
                        counts.append(int((logp.argmax(-1) == target.argmax(-1)).sum()))
                        divergences.append(
                            float(
                                F.kl_div(
                                    logp, target.softmax(-1), reduction="batchmean"
                                )
                                / logp.size(1)
                            )
                        )
                    prefix = f"{region}_" if exposure else ""
                    report[f"{prefix}terminal_train_matches"] = sum(counts)
                    report[f"{prefix}terminal_train_kl"] = sum(divergences) / len(
                        divergences
                    )
        snapshots = [(arm, values, report["selected"])]
        if fixed_step:
            terminal = [p.detach().clone() for p in params]
            snapshots.append((f"{arm}_step{terminal_step}", terminal, terminal_step))
        if directional or full_middle:
            snapshots = snapshots[-1:]
        evaluated = {}
        for name, selected_values, step in snapshots:
            if step not in evaluated:
                restore(params, selected_values)
                with t.inference_mode():
                    sample = predict("validation", slice(0, 2))
                    folded = load_student(source, weights).requires_grad_(False)
                    shared = folded.transformer.h
                    factors = configure(folded, full_weights)
                    restore(
                        [p for p in folded.parameters() if p.requires_grad],
                        selected_values,
                    )
                    fold_adapters(factors)
                    t.testing.assert_close(
                        folded(data["validation"][:2, :-1], use_cache=False).logits,
                        sample,
                        atol=4e-4,
                        rtol=5e-5,
                    )
                    for i in (1, 3):
                        assert {id(p) for p in shared[i].parameters()} == {
                            id(p) for p in shared[i + 1].parameters()
                        }
                    evaluated[step] = evaluate(folded)
                    if full_middle:
                        evaluated[step]["deployed_parameters"] = sum(
                            p.numel() for p in folded.parameters()
                        )
            results[name] = dict(evaluated[step], fit=dict(report, selected=step))

    for arm, supervised in objectives.items():
        fit_arm(arm, supervised)
    with weights.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    rec = {
        "seed": seed,
        "checkpoint": digest,
        "windows": hashes,
        "schedule": [x.tolist() for x in schedule],
        "boundaries": list(zip(STUDENT_BOUNDARIES, TEACHER_BOUNDARIES, strict=True)),
        "scales": [float(s) for s in scales],
        "teacher": test_ref.argmax(-1).flatten().tolist(),
        "actual": actual.tolist(),
        "expected": expected,
        "results": results,
    }
    if exposure:
        rec["exposure_schedules"] = {
            arm: [x.tolist() for x in plan] for arm, plan in schedules.items()
        }
    if directional:
        rec["calibration"] = calibration
    if coverage:
        rec["projection_learning"] = learning
    if latest_boundary:
        rec["supervision"] = {
            arm: [STUDENT_BOUNDARIES[i] for i in indices]
            for arm, indices in objectives.items()
        }
    (output / f"{seed}.json").write_text(
        json.dumps(rec, separators=(",", ":")) + chr(10)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("source", "corpus", "weights", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("--fixed-step", action="store_true")
    parser.add_argument("--latest-boundary", action="store_true")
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
    t.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / f"{args.seed}.json").exists():
        parser.error("seed already recorded")
    run(
        args.source,
        args.corpus,
        args.weights,
        args.output,
        args.seed,
        args.fixed_step,
        args.latest_boundary,
        args.directional,
        args.coverage,
        args.multiple_rivals,
        args.full_middle,
        args.exposure,
    )
