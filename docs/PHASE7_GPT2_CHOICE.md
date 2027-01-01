# GPT-2 teacher-choice distillation

Test whether a hard teacher-choice term improves agreement beyond full-distribution distillation. Reconstruct the pair-shared six-call local student on each of the same five WikiText-2 splits 1701–1705. Keep the same train inputs, update sampler, factor initialization, rank, 12 updates and validation KL selection as the previous full-distribution continuation. Replace half of that objective with ordinary cross-entropy against the teacher's highest-logit token. The comparison is to the prior soft-only runs, which are regenerated and checked at the shared local starting point. Soft and hard cross-entropies have different scales and the mixture changes the gradient scale as well as the target. Use the previous held-out next-token and free generation protocols. The five prompts were already used as diagnostics. No tokens from the prompts are used in fitting. The corpus sample is small and test reuse means this is an exploratory paired comparison.

For resources use the preselected seed 1701 trained checkpoint. Time teacher and trained shared inference with eight-token equal-length inputs on a single CPU thread. Use two warmups and five interleaved measurements at batch sizes 1, 8, 32 and 128 for prefill and a cached final token. As in the previous resource report, the storage estimator excludes opaque backend workspace and input storage and does not measure process RSS. This is a different context length and weight checkpoint from the previous benchmark. The saved trained state is local and reproducible with the commands below.

```bash
for seed in 1701 1702 1703 1704 1705; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_choice \
    runs/gpt2-source runs/wikitext2 runs/gpt2-choice-new "$seed"
done
# Regenerate seed 1701 with its fused weights in a separate directory for timing.
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_choice \
  runs/gpt2-source runs/wikitext2 runs/gpt2-choice-weights 1701 \
  --weights runs/gpt2-choice/1701-shared.pt
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.bench_gpt2 \
  runs/gpt2-source runs/gpt2-choice-bench --shared-weights runs/gpt2-choice/1701-shared.pt \
  --length 8 --repeats 5
```

[Source revisions and dataset checksums](PHASE7_GPT2_DISTILL.md).

Rebuild the paired seed table with:

```bash
python -m ard6.verify_gpt2_choice evidence/p7-gpt2-choice evidence/p7-gpt2-e2e
```

The audit checks identical local starting predictions, the recorded validation selection, and reported greedy prefixes. Intervals use paired seed differences with four degrees of freedom and are descriptive.

## Fidelity results

| Continuation | Teacher Top-1 agreement | Teacher-to-student KL (nats/token) | Next-token NLL (nats/token) | Mean common greedy prefix |
|---|---:|---:|---:|---:|
| Soft distribution only | 8.70% | 3.51 | 8.44 | 0.12 |
| Soft distribution and hard teacher choice | 11.51% | 3.62 | 8.57 | 0.32 |

The paired Top-1 change was +2.81 pp (descriptive 95% interval −1.77 to +7.39). Paired KL increased by 0.11 nats/token (+0.01 to +0.21) and NLL by 0.13 (+0.03 to +0.22). Thus the hard term shifted the observed decision metric upward while worsening probability metrics. Free generation still diverged almost immediately. All 200 cache/full Top-1 comparisons agreed internally for the hard-term student. The locally fitted starting predictions were reproduced exactly for every seed. This remains far short of the teacher fidelity target.

[Per-seed runs and paired summaries](../evidence/p7-gpt2-choice).

## Trained CPU resource measurements

For the preselected trained seed 1701, the shared student had lower median latency and estimated peak tensor bytes than the teacher in all eight batch/operation comparisons. Across batches 1, 8, 32 and 128 the observed speedup ranged from 1.33× to 1.67× for prefill and 1.25× to 1.75× for a cached token. At batch 128, the median speedups were 1.52× and 1.25×. Cached decode peak tensor storage fell from 678.0 to 345.8 MB (decimal), and KV tensors from 75.5 to 37.7 MB. Serialized storage fell from 497.8 to 242.6 MB. The benchmark uses an eight-token context and five timing samples on one host. It does not establish throughput at realistic context lengths or quality-equivalent deployment. The environment record contains the SHA-256 of the measured checkpoint. The checkpoint audit reloads that state into the shared architecture and verifies its held-out Top-1 IDs against the original fit.

[Raw latency samples, resource table and checkpoint identity](../evidence/p7-gpt2-choice-resources).
