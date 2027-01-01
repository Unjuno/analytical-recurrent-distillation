# GPT-2 shared depth comparison

Compare the previous six-call shared GPT-2 student with an eight-call student, using the same teacher, WikiText-2 windows (seeds 1701–1705), rank, optimizer, 24 local updates per pair, 12 global updates, loss and validation selection. The eight-call student forms four pairs from the mean of consecutive groups of three teacher blocks. Local target boundaries are 0, 2, 3, 5, 6, 8, 9, 11 and 12. Six calls use three pairs from groups of four, with boundaries every two teacher blocks. Each pair has a shared affine parameter set and separate cache slots for its two uses. The eight-call model uses more parameters and local updates in total, so this experiment tests a quality/resource tradeoff as opposed to attributing any difference to depth alone.

The hypothesis is that retaining more sequential computation reduces distillation error. The competing hypothesis is that coarse averaging and local approximations cause irrecoverable residual error even with eight calls at this budget. Score the same next-token targets and five fixed generation prompts. Reuse six-call quality outputs from the preceding experiment and benchmark both trained seed-1701 checkpoints together against the same teacher. Record eight-token fixed-context prefill and cached single-token CPU time, estimated peak tensor bytes and cache occupancy across batches 1, 8, 32 and 128. Benchmark order is rotated after two warmups, with three timing observations per cell. This is a single-host fixed-workload measurement.

```bash
for seed in 1701 1702 1703 1704 1705; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_choice \
    runs/gpt2-source runs/wikitext2 runs/gpt2-depth-new "$seed" --calls 8
done
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_choice \
  runs/gpt2-source runs/wikitext2 runs/gpt2-depth-weights 1701 --calls 8 \
  --weights runs/gpt2-depth/1701-shared8.pt
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.bench_gpt2 \
  runs/gpt2-source runs/gpt2-depth-bench --shared-weights runs/gpt2-choice/1701-shared.pt \
  --shared8-weights runs/gpt2-depth/1701-shared8.pt --length 8 --repeats 3
```

[Model and dataset checksums](PHASE7_GPT2_DISTILL.md) and [six-call protocol](PHASE7_GPT2_CHOICE.md).

Rebuild the paired summary and figure using:

```bash
python -m ard6.verify_gpt2_depth evidence/p7-gpt2-depth evidence/p7-gpt2-choice
python -m ard6.plot_gpt2_depth evidence/p7-gpt2-depth evidence/p7-gpt2-depth-resources
```

A tiny random GPT-2 smoke check verified three greedy steps against full-prefix recomputation for each of the 6-, 8- and 12-call sharing constructions. The pretrained benchmark uses full test prompts and separately reloads the measured seed's folded weights.

## Held-out fidelity results

| Shared construction | Teacher Top-1 | KL (nats/token) | NLL (nats/token) | Mean matching prefix |
|---|---:|---:|---:|---:|
| Six calls | 11.51% | 3.62 | 8.57 | 0.32 |
| Eight calls | 13.80% | 3.48 | 8.44 | 0.40 |

The paired agreement change was +2.29 pp (descriptive 95% interval −1.74 to +6.33). KL and NLL also fell slightly on average, and their paired intervals included zero. The eight-call variant still diverged early in greedy generation. Its largest absolute cached/full logit difference was 1.60e−4, and all 200 tested positions matched internally by Top-1. The teacher has 124.44 million parameters, while the six- and eight-call shared students have 60.65 and 67.74 million, respectively. These findings do not support near-teacher behavior at either shared depth. The eight-call model also reduces block calls by only one-third, below the 50% target.

[Raw quality trials and paired uncertainty](../evidence/p7-gpt2-depth).

## Trained CPU resource results

At batch 128 with eight tokens, six and eight calls gave respective prefill speedups of 3.00× and 1.80× and cached-token speedups of 2.36× and 1.78× against the teacher in this session. Eight-call decode occupied about 400 MB in estimated peak tensors compared with 346 MB for six calls and 678 MB for the teacher. At the same point, cached tensors occupied 50.3 MB for eight calls and 37.7 MB for six calls, compared with 75.5 MB for the teacher. The eight-call readout keeps the fixed vocabulary projection, yielding 77.0% of the teacher's nominal MACs for this cached workload versus 65.6% at six calls. Serialized sizes were 271.0 MB, 242.6 MB and 497.8 MB respectively.

The resource estimates exclude backend workspace and process RSS. The CPU timing was one fixed-length session with three samples per case, and the six-call speed differs from the earlier session. Treat the relative numbers as workload observations, not stable speed guarantees. Eight calls traded slower inference and more bytes than six calls for a modest mean gain in teacher agreement. No model in this experiment preserved GPT-2 generation.

![Paired fidelity and latency tradeoffs](../evidence/p7-gpt2-depth/tradeoff.png)

[CPU timing and storage data](../evidence/p7-gpt2-depth-resources).

Eight-call prefill at batch 8 was a performance regression in this session (0.78× teacher speed). All other eight-call cells were faster than the teacher. The checkpoint reload audit reproduced all 384 held-out Top-1 predictions for the timed eight-call model.
