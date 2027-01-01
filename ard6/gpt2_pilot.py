"""GPT-2 Small zero-shot weight-sharing baseline and cache/generation audit."""

import argparse
import copy
import json
from pathlib import Path
from time import perf_counter

import torch as t
from torch.nn import functional as F
import transformers
from transformers import AutoTokenizer, GPT2LMHeadModel


PROMPTS = (
    (
        "The capital of France is",
        "A triangle has three",
        "The first day of the year is",
        "Water freezes when",
    ),
    (
        "Once upon a time in a small village",
        "A train stopped beside the river",
        "The robot opened its eyes and",
        "At the edge of the forest stood",
    ),
    (
        "Explain how a seed grows:",
        "The main reason for the delay was",
        "To make a cup of tea, first",
        "A simple way to organize the notes is",
    ),
    (
        "def add_two_numbers(a, b):",
        "SELECT name FROM customers WHERE",
        "The sum of twenty and five is",
        "The next number in 2, 4, 6, 8 is",
    ),
    (
        "The weather report said that",
        "Dear colleague, thank you for",
        "In the museum we found",
        "Over the next few weeks, the team will",
    ),
)


def anchored_six_boundaries(early_span, allocation=(2, 2)):
    if early_span not in (4, 5):
        raise ValueError("expected an early span of four or five teacher blocks")
    if allocation not in ((2, 2), (3, 1)):
        raise ValueError("expected a 2+2 or 3+1 call allocation")
    spans = ((1, early_span), (1 + early_span, 10 - early_span))
    return (
        1,
        *(
            start + (size * step + calls // 2) // calls
            for (start, size), calls in zip(spans, allocation)
            for step in range(1, calls + 1)
        ),
    )


def paired_stage(teacher, shared, calls, anchored=False, early_span=5, allocation=None):
    if calls not in (6, 8, 12):
        raise ValueError("expected 6, 8, or 12 calls")
    if anchored and (not shared or calls not in (6, 8)):
        raise ValueError("anchors require a shared six- or eight-call configuration")
    if allocation is not None and not (anchored and calls == 6 and shared):
        raise ValueError("custom allocation requires six shared calls with anchors")
    span = 24 // calls
    config = copy.deepcopy(teacher.config)
    config.n_layer = calls
    model = GPT2LMHeadModel(config).eval()
    for name in ("wte", "wpe", "ln_f"):
        getattr(model.transformer, name).load_state_dict(
            getattr(teacher.transformer, name).state_dict()
        )
    if not shared:
        for stage, target in enumerate(model.transformer.h):
            target.load_state_dict(
                teacher.transformer.h[(stage + 1) * 12 // calls - 1].state_dict()
            )
        return model
    offset = int(anchored)
    if anchored:
        for stage in (0, -1):
            model.transformer.h[stage].load_state_dict(
                teacher.transformer.h[stage].state_dict()
            )
        if calls == 6:
            start, split, end = anchored_six_boundaries(early_span)[::2]
            groups = [(start, split), (split, end)]
        else:
            groups = [(1, 4), (4, 8), (8, 11)]
    else:
        groups = [(span * group, span * (group + 1)) for group in range(calls // 2)]
    group_calls = allocation if allocation is not None else (2,) * len(groups)
    cursor = offset
    for (start, end), count in zip(groups, group_calls, strict=True):
        source = [teacher.transformer.h[j].state_dict() for j in range(start, end)]
        averaged = {
            name: t.stack([state[name] for state in source]).mean(0)
            for name in source[0]
        }
        first = model.transformer.h[cursor]
        first.load_state_dict(averaged)
        for stage in range(cursor + 1, cursor + count):
            repeated = model.transformer.h[stage]
            for name, parameter in first.named_parameters():
                parent, _, key = name.rpartition(".")
                repeated.get_submodule(parent).register_parameter(key, parameter)
            assert first.attn.layer_idx != repeated.attn.layer_idx
            assert {id(p) for p in first.parameters()} == {
                id(p) for p in repeated.parameters()
            }
        cursor += count
    assert cursor + offset == calls
    return model


def six_stage(teacher, shared):
    return paired_stage(teacher, shared, 6)


def cache_size(cache):
    return sum(layer.keys.nbytes + layer.values.nbytes for layer in cache.layers)


@t.inference_mode()
def decode(model, ids, count):
    output = model(ids, use_cache=True)
    current = ids
    steps = []
    max_error = 0.0
    agree = 0
    start = perf_counter()
    for _ in range(count):
        uncached = model(current, use_cache=False).logits[:, -1]
        cached = output.logits[:, -1]
        max_error = max(max_error, (uncached - cached).abs().max().item())
        agree += int(t.equal(uncached.argmax(1), cached.argmax(1)))
        t.testing.assert_close(uncached, cached, rtol=1e-4, atol=3e-4)
        token = cached.argmax(1, keepdim=True)
        steps.append(token.item())
        current = t.cat((current, token), dim=1)
        output = model(token, past_key_values=output.past_key_values, use_cache=True)
    return (
        steps,
        max_error,
        agree,
        cache_size(output.past_key_values),
        perf_counter() - start,
    )


@t.inference_mode()
def run(source, path):
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    teacher = GPT2LMHeadModel.from_pretrained(
        source, local_files_only=True, attn_implementation="eager"
    ).eval()
    models = {
        "teacher": teacher,
        "untied6": six_stage(teacher, False),
        "shared6": six_stage(teacher, True),
    }
    stats = []
    for group, prompts in enumerate(PROMPTS):
        for index, prompt in enumerate(prompts):
            ids = tokenizer(prompt, return_tensors="pt").input_ids
            generation = {
                name: decode(model, ids, 12) for name, model in models.items()
            }
            teacher_tokens = generation["teacher"][0]
            forced = t.cat((ids, t.tensor([teacher_tokens[:-1]])), dim=1)
            teacher_logits = teacher(forced, use_cache=False).logits[
                :, ids.shape[1] - 1 :
            ]
            for name, model in models.items():
                tokens, error, cache_agreement, cache_bytes, audit_seconds = generation[
                    name
                ]
                predicted = model(forced, use_cache=False).logits[:, ids.shape[1] - 1 :]
                prefix = next(
                    (
                        i
                        for i, (a, b) in enumerate(zip(tokens, teacher_tokens))
                        if a != b
                    ),
                    12,
                )
                stats.append(
                    dict(
                        group=group,
                        index=index,
                        prompt=prompt,
                        model=name,
                        tokens=tokens,
                        agreement=(predicted.argmax(-1) == teacher_logits.argmax(-1))
                        .float()
                        .mean()
                        .item(),
                        kl=F.kl_div(
                            predicted.log_softmax(-1),
                            teacher_logits.softmax(-1),
                            reduction="batchmean",
                        ).item()
                        / 12,
                        greedy_prefix=prefix,
                        cache_max_error=error,
                        cache_agreement=cache_agreement,
                        cache_bytes=cache_bytes,
                        audit_seconds=audit_seconds,
                        unique_parameters=sum(p.numel() for p in model.parameters()),
                    )
                )
    path.write_text(
        json.dumps(
            dict(
                torch=t.__version__,
                transformers=transformers.__version__,
                revision=(source / "revision.txt").read_text().strip(),
                rows=stats,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    t.set_num_threads(1)
    run(args.source, args.output)
