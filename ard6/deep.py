from .data import split
import torch as t
from torch import nn
from torch.nn import functional as F
import sys
from pathlib import Path
from time import perf_counter


def forward(p, x, trace=False, states=None):
    layers = p["layers"]
    h = F.linear(x, *layers[0]).relu()
    for i in range(p["calls"]):
        weight, bias = layers[1 + i % (len(layers) - 2)]
        if "step_biases" in p:
            bias = p["step_biases"][i]
        h = h + 0.25 * F.linear(h, weight, bias).relu()
        if states is not None:
            states.append(h)
    logits = F.linear(h, *layers[-1])
    return (logits, h, p["calls"]) if trace else logits


@t.no_grad()
def initialize_recurrent(block, teacher, inputs, mode):
    layers = teacher["layers"]
    if mode == "translation_mean_init":
        block.weight.copy_(t.stack([w for w, _ in layers[1:-1]]).mean(0))
        block.bias.copy_(t.stack([b for _, b in layers[1:-1]]).mean(0))
        return
    states = [F.linear(inputs, *layers[0]).relu()]
    forward(teacher, inputs, states=states)
    boundaries = (0, 3, 5, 8)
    source = t.cat([states[i] for i in boundaries[:-1]]).double()
    target = (
        4
        * t.cat(
            [states[j] - states[i] for i, j in zip(boundaries, boundaries[1:])]
        ).double()
    )
    design = F.pad(source, (0, 1), value=1)
    penalty = 0.01 * t.eye(design.shape[1], dtype=design.dtype)
    solution = t.linalg.solve(design.T @ design + penalty, design.T @ target)
    block.weight.copy_(solution[:-1].T)
    block.bias.copy_(solution[-1])


def train(
    task,
    seed,
    boundary=False,
    wide=False,
    bisect=False,
    mixture=False,
    local=False,
    hybrid=False,
    trajectory=False,
    anneal=False,
    fitted=False,
    freeze=False,
    step_bias=False,
    ranking=False,
    calibration=False,
):
    x, y, c, (tr, va, te) = split(task, seed)
    X, Y, V = x[tr], y[tr], x[va]
    models = {}
    times = {}
    history = {}
    modes = (
        ("teacher", "shallow", "mix", "margin", "boundary", "boundary_margin")
        if boundary
        else ("teacher", "shallow", "labels", "distill", "mix")
    )
    if bisect:
        modes = ("teacher", "random_segment", "bisected_segment")
    if mixture:
        modes = (*modes, "mixed_segment")
    if local:
        modes = ("teacher", "random_segment", "pixel_noise", "translation")
    if hybrid:
        modes = ("teacher", "translation", "translation_label25", "translation_label50")
    if trajectory:
        modes = ("teacher", "translation", "translation_final", "translation_path")
    if anneal:
        modes = ("teacher", "translation", "translation_path", "translation_anneal")
    if fitted:
        modes = (
            "teacher",
            "translation",
            "translation_mean_init",
            "translation_ridge_init",
        )
    if freeze:
        modes = (
            "teacher",
            "translation",
            "translation_mean_init",
            "translation_frozen",
            "translation_mean_init_frozen",
        )
    if step_bias:
        modes = (
            "teacher",
            "translation",
            "translation_mean_init",
            "translation_step",
            "translation_mean_init_step",
        )
    if ranking:
        modes = (
            "teacher",
            "translation_mean_init_step",
            "translation_match_step",
            "translation_hinge_step",
        )
    if calibration:
        modes = ("teacher", "translation_mean_init_step")
    for mode in modes:
        width = 192 if wide and mode != "teacher" and mode != "shallow" else 128
        start = perf_counter()
        teacher = mode == "teacher"
        calls = 8 if teacher else 3
        count = calls if mode in ("teacher", "shallow") else 1
        t.manual_seed(seed)
        net = nn.ModuleList(
            [
                nn.Linear(x.size(1), width),
                *[nn.Linear(width, width) for _ in range(count)],
                nn.Linear(width, c),
            ]
        )
        p = dict(mode=mode, calls=calls, layers=[(a.weight, a.bias) for a in net])
        if not teacher:
            w = models["teacher"]["layers"]
            with t.no_grad():
                for j in [0, -1]:
                    for a, b in zip(p["layers"][j], w[j]):
                        if a.ndim == 2:
                            a[: b.shape[0], : b.shape[1]].copy_(b)
                        else:
                            a[: b.shape[0]].copy_(b)
        initial_mode = mode.removesuffix("_frozen").removesuffix("_step")
        if mode in ("translation_match_step", "translation_hinge_step"):
            initial_mode = "translation_mean_init"
        if initial_mode.endswith("_init"):
            initialize_recurrent(net[1], models["teacher"], X, initial_mode)
        if mode.endswith("_frozen"):
            net[0].requires_grad_(False)
            net[-1].requires_grad_(False)
        if mode.endswith("_step"):
            net[1].bias.requires_grad_(False)
            net.register_parameter(
                "step_biases", nn.Parameter(net[1].bias.detach().repeat(calls, 1))
            )
            p["step_biases"] = net.step_biases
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
                if mode in ("mix", "margin", "boundary", "boundary_margin"):
                    alpha = t.rand((len(idx), 1), generator=mixgen) * 0.5
                    partner = (
                        X[neighbors[idx]]
                        if mode.startswith("boundary")
                        else u.roll(1, 0)
                    )
                    u = t.cat([u, u.lerp(partner, alpha)])
                segment = mode in (
                    "random_segment",
                    "bisected_segment",
                    "mixed_segment",
                    "pixel_noise",
                    "translation",
                    "translation_label25",
                    "translation_label50",
                    "translation_final",
                    "translation_path",
                    "translation_anneal",
                    "translation_mean_init",
                    "translation_ridge_init",
                    "translation_frozen",
                    "translation_mean_init_frozen",
                    "translation_step",
                    "translation_mean_init_step",
                    "translation_match_step",
                    "translation_hinge_step",
                )
                if segment:
                    low = u
                    high = X[neighbors[idx]]
                    origin = train_logits[idx].argmax(1)
                    if mode == "mixed_segment":
                        use_bisection = ((idx + ep) % 2 == 0)[:, None]
                    else:
                        use_bisection = t.full(
                            (len(idx), 1), mode == "bisected_segment"
                        )
                    for _ in range(5):
                        draw = t.rand((len(idx), 1), generator=mixgen)
                        fraction = t.where(use_bisection, 0.5, draw)
                        mid = low.lerp(high, fraction)
                        if mode == "pixel_noise":
                            noise = t.randn(u.shape, generator=mixgen)
                            mid = (u + 0.12 * noise).clamp(0, 1)
                        elif mode.startswith("translation"):
                            images = u.reshape(-1, 1, 8, 8)
                            transform = t.eye(2, 3).expand(len(u), 2, 3).clone()
                            # One normalized unit covers four pixels for align_corners=False.
                            transform[:, :, 2] = (
                                t.rand((len(u), 2), generator=mixgen) - 0.5
                            ) / 4
                            grid = F.affine_grid(
                                transform, images.shape, align_corners=False
                            )
                            mid = F.grid_sample(
                                images, grid, align_corners=False
                            ).flatten(1)
                        teacher_states = [] if trajectory else None
                        mid_logits = forward(
                            models["teacher"], mid, states=teacher_states
                        )
                        same = (mid_logits.argmax(1) == origin)[:, None]
                        low = t.where(use_bisection & same, mid, low)
                        high = t.where(use_bisection & ~same, mid, high)
                    u = t.cat([u, mid])
                student_states = [] if trajectory and not teacher else None
                out = forward(p, u, states=student_states)
                if teacher or mode == "labels":
                    loss = F.cross_entropy(out, Y[idx])
                else:
                    ref = (
                        forward(models["teacher"], u)
                        if mode in ("mix", "margin", "boundary", "boundary_margin")
                        else train_logits[idx]
                    )
                    if segment:
                        ref = t.cat([ref, mid_logits])
                    losses = 4 * F.cross_entropy(
                        out / 2, (ref / 2).softmax(1), reduction="none"
                    ) + 0.25 * F.cross_entropy(out, ref.argmax(1), reduction="none")
                    if mode.endswith("margin"):
                        top = ref.topk(2).values
                        weight = 1 + 4 * (-(top[:, 0] - top[:, 1]) / 2).exp()
                        losses = losses * (weight / weight.mean())
                    if mode.startswith("translation_label"):
                        weight = int(mode.removeprefix("translation_label")) / 100
                        original, augmented = losses.chunk(2)
                        supervised = F.cross_entropy(out[: len(idx)], Y[idx])
                        loss = (
                            (1 - weight) * original.mean()
                            + weight * supervised
                            + augmented.mean()
                        ) / 2
                    else:
                        loss = losses.mean()
                if mode in ("translation_match_step", "translation_hinge_step"):
                    reference_pair, classes = ref.topk(2, dim=1)
                    student_pair = out.gather(1, classes)
                    teacher_margin = reference_pair[:, 0] - reference_pair[:, 1]
                    student_margin = student_pair[:, 0] - student_pair[:, 1]
                    if mode == "translation_match_step":
                        loss = loss + 0.25 * F.smooth_l1_loss(
                            student_margin, teacher_margin
                        )
                    else:
                        loss = (
                            loss
                            + 0.25
                            * (teacher_margin.clamp(max=1) - student_margin)
                            .relu()
                            .mean()
                        )
                if trajectory and not teacher:
                    pairs = [
                        (student_states[j][len(idx) :], teacher_states[k])
                        for j, k in zip((0, 1, 2), (2, 4, 7))
                    ]
                    errors = t.stack(
                        [
                            (a - b).square().mean() / b.square().mean().clamp_min(1e-6)
                            for a, b in pairs
                        ]
                    )
                    if mode == "translation_final":
                        loss = loss + errors[-1]
                    elif mode == "translation_path":
                        loss = loss + errors.mean()
                    elif mode == "translation_anneal":
                        duration = epochs // 2
                        loss = loss + max(0.0, 1 - ep / duration) * errors.mean()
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
                    if "step_biases" in p:
                        models[mode]["step_biases"] = p["step_biases"].detach().clone()
                        weight, _ = models[mode]["layers"][1]
                        models[mode]["layers"][1] = (weight, None)
        if teacher:
            train_logits = forward(models[mode], X)
            if boundary or bisect:
                classes = train_logits.argmax(1)
                distance = t.cdist(X, X).masked_fill(
                    classes[:, None] == classes[None, :], float("inf")
                )
                neighbors = distance.argmin(1)
            val_top = forward(models[mode], V).argmax(1)
        times[mode] = perf_counter() - start
    return models, times, x[te], y[te], history


if __name__ == "__main__":
    root = Path(sys.argv[1])
    root.mkdir(parents=True, exist_ok=True)
    boundary = "--boundary" in sys.argv
    mixture = "--mixture" in sys.argv
    anneal = "--anneal" in sys.argv
    trajectory = "--trajectory" in sys.argv or anneal
    hybrid = "--hybrid" in sys.argv or trajectory
    ranking = "--ranking" in sys.argv
    step_bias = "--step-bias" in sys.argv or ranking
    freeze = "--freeze" in sys.argv
    fitted = "--fitted" in sys.argv or freeze or step_bias
    local = "--local" in sys.argv or hybrid or fitted
    bisect = "--bisect" in sys.argv or mixture or local
    seeds = (
        range(1301, 1306)
        if ranking
        else range(1201, 1206)
        if step_bias
        else range(1101, 1106)
        if freeze
        else range(1001, 1006)
        if fitted
        else range(901, 906)
        if anneal
        else range(801, 806)
        if trajectory
        else range(701, 706)
        if hybrid
        else range(601, 606)
        if local
        else range(501, 506)
        if mixture
        else range(401, 406)
        if bisect
        else range(301, 306)
        if boundary
        else range(201, 206)
    )
    if local and sys.argv[2] != "digits":
        raise ValueError("--local requires digits")
    for s in seeds:
        task = sys.argv[2]
        print(task, s, flush=True)
        with (root / f"{task}-{s}.pt").open("xb") as f:
            t.save(
                train(
                    task,
                    s,
                    boundary,
                    "--wide" in sys.argv,
                    bisect,
                    mixture,
                    local,
                    hybrid,
                    trajectory,
                    anneal,
                    fitted,
                    freeze,
                    step_bias,
                    ranking,
                ),
                f,
            )
