"""Test functional impact of removing low-energy folded adapter directions."""

import argparse
import hashlib
import json
from pathlib import Path

import torch as t
from transformers import AutoTokenizer, GPT2LMHeadModel

from .gpt2_distill import score, windows
from .gpt2_pilot import PROMPTS, decode, paired_stage


def matrices():
    return [
        f"transformer.h.{stage}.{name}.weight"
        for stage in (1, 3)
        for name in ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj")
    ]


def fresh_windows(corpus, tokenizer):
    seen = {
        tuple(row)
        for seed in range(1701, 1706)
        for row in windows(corpus, tokenizer, "test", seed + 20000, 24).tolist()
    }
    result = {}
    for seed in range(3201, 3206):
        chosen = []
        for row in windows(corpus, tokenizer, "test", seed, 64).tolist():
            key = tuple(row)
            if key not in seen:
                seen.add(key)
                chosen.append(row)
            if len(chosen) == 16:
                break
        assert len(chosen) == 16
        result[seed] = t.tensor(chosen)
    return result


@t.inference_mode()
def run(source, corpus, weights16, weights64, output):
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    teacher = GPT2LMHeadModel.from_pretrained(
        source, local_files_only=True, attn_implementation="eager"
    ).eval()
    model = paired_stage(teacher, True, 6, anchored=True).eval()
    state = model.state_dict()
    keys = matrices()
    base = {key: state[key].double() for key in keys}
    tests = fresh_windows(corpus, tokenizer)
    targets = {
        seed: teacher(x[:, :-1], use_cache=False).logits for seed, x in tests.items()
    }
    prompts = [tokenizer(group[0], return_tensors="pt").input_ids for group in PROMPTS]
    ref_generation = [decode(teacher, tokens, 6)[0] for tokens in prompts]
    rows, generations, spectra = [], [], []
    checkpoint_hashes = {}
    for training_rank, path in ((16, weights16), (64, weights64)):
        with path.open("rb") as stream:
            checkpoint_hashes[str(training_rank)] = hashlib.file_digest(
                stream, "sha256"
            ).hexdigest()
        trained = t.load(path, weights_only=True)
        model.load_state_dict(trained)
        for key in keys:
            tied = key.replace("h.1.", "h.2.").replace("h.3.", "h.4.")
            assert state[key].data_ptr() == state[tied].data_ptr()
            t.testing.assert_close(trained[key], trained[tied], atol=0, rtol=0)
        decomposition = {
            key: t.linalg.svd(trained[key].double() - base[key], full_matrices=False)
            for key in keys
        }
        reference = {seed: score(model, targets[seed], x) for seed, x in tests.items()}
        for rank in (0, 1, 2, 8, 32, "full"):
            for key, (u, s, vh) in decomposition.items():
                if rank == "full":
                    state[key].copy_(trained[key])
                else:
                    approximation = (u[:, :rank] * s[:rank]) @ vh[:rank]
                    state[key].copy_(base[key] + approximation)
                retained = (
                    1.0
                    if rank == "full"
                    else (s[:rank].square().sum() / s.square().sum()).item()
                )
                spectra.append(
                    dict(
                        training_rank=training_rank,
                        kept=rank,
                        matrix=key,
                        energy=retained,
                    )
                )
            for seed, x in tests.items():
                evaluated = score(model, targets[seed], x)
                top = t.tensor(evaluated.pop("token_top1"))
                full = t.tensor(reference[seed]["token_top1"])
                rows.append(
                    dict(
                        training_rank=training_rank,
                        kept=rank,
                        seed=seed,
                        checkpoint_agreement=(top == full).float().mean().item(),
                        **evaluated,
                    )
                )
                if rank == "full":
                    assert t.equal(top, full)
            if rank in (1, 8, "full"):
                for group, (prompt, ref) in enumerate(
                    zip(prompts, ref_generation, strict=True)
                ):
                    generated, error, agree, cache_bytes, _ = decode(model, prompt, 6)
                    prefix = next(
                        (j for j, (a, b) in enumerate(zip(generated, ref)) if a != b), 6
                    )
                    generations.append(
                        dict(
                            training_rank=training_rank,
                            kept=rank,
                            group=group,
                            prefix=prefix,
                            teacher_tokens=ref,
                            tokens=generated,
                            cache_matches=agree,
                            cache_error=error,
                            cache_bytes=cache_bytes,
                        )
                    )
    output.write_text(
        json.dumps(
            dict(
                torch=t.__version__,
                checkpoint_hashes=checkpoint_hashes,
                input_hashes={
                    seed: hashlib.sha256(x.numpy().tobytes()).hexdigest()
                    for seed, x in tests.items()
                },
                rows=rows,
                generation=generations,
                spectra=spectra,
            ),
            indent=2,
        )
        + chr(10)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("source", "corpus", "weights16", "weights64", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    t.set_num_threads(1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    run(args.source, args.corpus, args.weights16, args.weights64, args.output)
