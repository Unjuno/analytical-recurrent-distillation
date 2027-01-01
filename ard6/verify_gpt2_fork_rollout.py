"""Audit the common GPT-2 trajectory and paired offline rollout intervention."""

import argparse
import hashlib
import json
import struct
from pathlib import Path
from statistics import mean

from .verify_gpt2_data import write_summary
from .verify_gpt2_generation_gate import check_prefixes


def verify(root, prior):
    rows = []
    for seed in range(3201, 3206):
        new = json.loads((root / f"{seed}.json").read_text())
        old = json.loads((prior / f"{seed}.json").read_text())
        for key in ("seed", "checkpoint", "windows", "teacher", "actual", "expected"):
            assert new[key] == old[key]
        assert new["results"]["baseline"] == old["results"]["baseline"]
        a, b = new["results"]["rollout_steps12"], old["results"]["novel_steps12"]
        for key in ("ids", "rank", "generation"):
            assert a[key] == b[key]
        assert a["fit"]["selected"] == b["fit"]["selected"]
        assert a["fit"]["validation"] == b["fit"]["validation"]
        rollout, corpus = (
            new["results"]["rollout_steps24"],
            old["results"]["novel_steps24"],
        )
        schedule = rollout["fit"]["draws"]
        assert schedule == corpus["fit"]["draws"] and a["fit"]["draws"] == schedule[:12]
        assert rollout["fit"]["validation"][:5] == corpus["fit"]["validation"][:5]
        assert (
            rollout["fit"]["trainable_parameters"]
            == corpus["fit"]["trainable_parameters"]
            == 393216
        )
        audit = new["rollout_audit"]
        assert audit["at_step"] == 12
        changed = 0
        for i, original, generated in zip(
            (i for batch in schedule[12:] for i in batch),
            audit["corpus_tokens"],
            audit["generated_tokens"],
            strict=True,
        ):
            assert (
                len(original) == len(generated) == 17 and original[:9] == generated[:9]
            )
            assert (
                hashlib.sha256(struct.pack("<17q", *original)).hexdigest()
                == new["windows"]["train"][i]
            )
            changed += sum(
                x != y for x, y in zip(original[9:-1], generated[9:-1], strict=True)
            )
        assert changed == audit["changed_supervised_histories"] > 0
        row = dict(seed=seed, changed_input_tokens=changed)
        for name, arm in (
            ("baseline", old["results"]["baseline"]),
            ("common", a),
            ("corpus", corpus),
            ("rollout", rollout),
        ):
            if arm["fit"] is not None:
                trace = arm["fit"]["validation"]
                best = max(
                    (x for x in trace if x["kl"] <= trace[0]["kl"]),
                    key=lambda r: (r["agreement"], -r["kl"], -r["step"]),
                )
                assert best["step"] == arm["fit"]["selected"]
                row[f"{name}_selected"] = best["step"]
            assert (
                len(arm["ids"])
                == len(arm["rank"])
                == len(new["teacher"])
                == len(new["actual"])
                == 384
            )
            row[f"{name}_agreement"] = mean(
                x == y for x, y in zip(arm["ids"], new["teacher"], strict=True)
            )
            row[f"{name}_accuracy"] = mean(
                x == y for x, y in zip(arm["ids"], new["actual"], strict=True)
            )
            row[f"{name}_top100"] = mean(x <= 100 for x in arm["rank"])
            for metric in ("kl", "nll"):
                row[f"{name}_{metric}"] = arm[metric]
            for group, cases in arm["generation"].items():
                values, matches = [], 0
                for case, ref, baseline in zip(
                    cases,
                    new["expected"][group],
                    old["results"]["baseline"]["generation"][group],
                    strict=True,
                ):
                    check_prefixes(case["tokens"], ref, case["prefixes"])
                    assert case["cache_bytes"] == baseline["cache_bytes"]
                    values.extend(case["prefixes"])
                    matches += case["cache_matches"]
                row[f"{name}_{group}_prefix"] = mean(values)
                row[f"{name}_{group}_cache_matches"] = matches
        for k in ("agreement", "top100", "kl", "nll", "wiki_prefix", "hand_prefix"):
            row[f"rollout_minus_corpus_{k}"] = row[f"rollout_{k}"] - row[f"corpus_{k}"]
        rows.append(row)
    write_summary(root, "paired", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("prior", type=Path)
    args = parser.parse_args()
    verify(args.root, args.prior)
