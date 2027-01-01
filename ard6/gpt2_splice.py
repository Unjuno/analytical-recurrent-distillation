"""Fixed-weight factorial block restoration diagnostic for GPT-2."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch as t
from torch.nn import functional as F
from transformers import AutoTokenizer, GPT2LMHeadModel

from .gpt2_distill import score, windows
from .gpt2_pilot import PROMPTS, decode, paired_stage


def splice(teacher, student, early, late):
    """Build a diagnostic model with either shared middle pair replaced."""
    groups = [
        (student, (0,)),
        (teacher, tuple(range(1, 6))) if early else (student, (1, 2)),
        (teacher, tuple(range(6, 11))) if late else (student, (3, 4)),
        (student, (5,)),
    ]
    config = copy.deepcopy(teacher.config)
    config.n_layer = sum(len(indices) for _, indices in groups)
    target = GPT2LMHeadModel(config).eval()
    for key in ("wte", "wpe", "ln_f"):
        getattr(target.transformer, key).load_state_dict(
            getattr(student.transformer, key).state_dict()
        )
    stages = []
    offset = 0
    for model, indices in groups:
        for j, index in enumerate(indices):
            block = target.transformer.h[offset + j]
            source = model.transformer.h[index]
            block.load_state_dict(source.state_dict())
            if model is student and len(indices) == 2 and j == 1:
                for path, p in target.transformer.h[offset].named_parameters():
                    parent, _, key = path.rpartition(".")
                    block.get_submodule(parent).register_parameter(key, p)
            assert block.attn.layer_idx == offset + j
        offset += len(indices)
        stages.append(offset)
    return target, stages


@t.inference_mode()
def run(source, corpus, weights, output):
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    teacher = GPT2LMHeadModel.from_pretrained(
        source, local_files_only=True, attn_implementation="eager"
    ).eval()
    student = paired_stage(teacher, True, 6, anchored=True).eval()
    student.load_state_dict(t.load(weights, weights_only=True))
    for index in (0, -1):
        for k, p in teacher.transformer.h[index].state_dict().items():
            t.testing.assert_close(
                p, student.transformer.h[index].state_dict()[k], atol=0, rtol=0
            )
    pure, student_stages = splice(teacher, student, False, False)
    restored, teacher_stages = splice(teacher, student, True, True)
    probe = windows(corpus, tokenizer, "validation", 11701, 2)[:, :-1]
    t.testing.assert_close(
        pure(probe, use_cache=False).logits, student(probe, use_cache=False).logits
    )
    t.testing.assert_close(
        restored(probe, use_cache=False).logits, teacher(probe, use_cache=False).logits
    )
    del pure, restored
    models = {
        "student": (student, student_stages),
        "restore_early": splice(teacher, student, True, False),
        "restore_late": splice(teacher, student, False, True),
        "teacher": (teacher, teacher_stages),
    }
    excluded = {
        tuple(r)
        for seed in range(1701, 1706)
        for r in windows(corpus, tokenizer, "test", seed + 20000, 24).tolist()
    }
    rows = []
    for seed in range(2801, 2806):
        accepted = []
        for row in windows(corpus, tokenizer, "test", seed, 64).tolist():
            value = tuple(row)
            if value not in excluded:
                accepted.append(row)
                excluded.add(value)
            if len(accepted) == 24:
                break
        assert len(accepted) == 24
        x = t.tensor(accepted)
        ref = teacher(x[:, :-1], use_cache=False, output_hidden_states=True)
        for name, (model, stages) in models.items():
            got = model(x[:, :-1], use_cache=False, output_hidden_states=True)
            logits = got.logits
            kl = (
                F.kl_div(
                    logits.log_softmax(-1),
                    ref.logits.softmax(-1),
                    reduction="batchmean",
                )
                / x[:, :-1].shape[1]
            )
            mse = []
            for i, j in zip(stages, teacher_stages):
                a, b = got.hidden_states[i], ref.hidden_states[j]
                mse.append(
                    (
                        a.sub(b).square().mean() / b.square().mean().clamp_min(1e-8)
                    ).item()
                )
            rows.append(
                dict(
                    seed=seed,
                    model=name,
                    calls=model.config.n_layer,
                    parameters=sum(p.numel() for p in model.parameters()),
                    agreement=(logits.argmax(-1) == ref.logits.argmax(-1))
                    .float()
                    .mean()
                    .item(),
                    nll=F.cross_entropy(
                        logits.flatten(0, 1), x[:, 1:].flatten()
                    ).item(),
                    kl=kl.item(),
                    relative_state_mse=mse,
                    test_hash=hashlib.sha256(x.numpy().tobytes()).hexdigest(),
                )
            )
    generation = []
    for group, prompts in enumerate(PROMPTS):
        prompt = prompts[0]
        ids = tokenizer(prompt, return_tensors="pt").input_ids
        expected = decode(teacher, ids, 8)[0]
        for name, (model, _) in models.items():
            generated, error, agree, cache_bytes, _ = decode(model, ids, 8)
            prefix = next(
                (i for i, (a, b) in enumerate(zip(generated, expected)) if a != b), 8
            )
            generation.append(
                dict(
                    group=group,
                    model=name,
                    prefix=prefix,
                    teacher_tokens=expected,
                    tokens=generated,
                    cache_error=error,
                    cache_agreement=agree,
                    cache_bytes=cache_bytes,
                )
            )
    with weights.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    output.write_text(
        json.dumps(
            dict(
                checkpoint_sha256=digest,
                torch=t.__version__,
                rows=rows,
                generation=generation,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("source", "corpus", "weights", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    t.set_num_threads(1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    run(args.source, args.corpus, args.weights, args.output)
