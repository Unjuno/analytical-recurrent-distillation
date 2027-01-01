# GPT-2 final LayerNorm calibration

Hold all shared recurrent weights, embeddings and the tied vocabulary readout fixed. Change only the existing 768 scale and 768 bias terms at the final LayerNorm. On held-out WikiText-2 sampling seeds 1901–1905, compare the unmodified seed-1701 anchored six-call checkpoint with two calibration arms. Each arm uses the same 32 training windows, eight validation windows and 24 test windows from the corresponding official partitions.

The hidden-target arm estimates one affine regression per final normalized coordinate against the teacher's final hidden state. Ridge penalties 0.01, 0.1 and 1 pull the slope toward its existing value. For each fit, choose the strength from (0, 0.25, 0.5, 1) using validation teacher KL. Strength zero retains the original parameters. The logits arm uses 32 AdamW updates of batch four against the teacher distribution with learning rate 0.003 and no weight decay, selecting by validation teacher KL over step 0 and every four updates. Frozen normalized features allow training these parameters without recurrent backpropagation. It uses the same number of training windows as the hidden fit, with different offline computation. Calibration time excludes extracting teacher targets and student features.

The hypothesis is that the fixed student may already retain useful output information that a small existing affine readout can calibrate. The competing hypothesis is that collapsed intermediate distinctions cannot be recovered by per-coordinate scales and biases. Report teacher-forced agreement, NLL and KL, and free-generation prefix on five fixed prompts. The latter prompts are held out from calibration and repeated across seeds, so those results describe variation over calibration runs on the same prompts. All outcomes come from one starting checkpoint. Cache/full Top-1 checks use each model's own continuation. Inference topology, parameter count and KV shape do not change.

```bash
for seed in 1901 1902 1903 1904 1905; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_norm_calibration \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
    runs/gpt2-norm-calibration-new "$seed"
done
```

[Model and dataset hashes](PHASE7_GPT2_DISTILL.md) and [starting checkpoint reconstruction](PHASE7_GPT2_BUDGET.md).

Recompute the paired summaries and disjoint-window audit with:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.verify_gpt2_norm_calibration \
  evidence/p7-gpt2-norm-calibration --windows runs/gpt2-source runs/wikitext2
```

The audit checks checkpoint identity, validation-based selection, unchanged parameter counts and exact-match greedy prefixes. The reported paired intervals are descriptive and do not estimate training variability of the frozen recurrent base.

## Results

| Condition | Teacher Top-1 | Next-token NLL | Teacher KL | Mean greedy prefix |
|---|---:|---:|---:|---:|
| Frozen base | 21.35% | 7.541 | 2.351 | 1.00 |
| Hidden-state fit | 22.76% | 7.402 | 2.243 | 0.80 |
| Logit fit | 22.92% | 7.307 | 2.170 | 0.96 |

The logit fit reduced NLL by 0.234 nats/token (descriptive paired 95% interval −0.275 to −0.193) and KL by 0.181 (−0.208 to −0.153). Its Top-1 change was +1.56 pp (−0.39 to +3.52). Hidden-state fitting also lowered both distribution errors in all five sets, but did not improve free-generation matching. No variant exceeded a two-token matching prefix. Each variant retained all 150 of its own cache/full Top-1 decisions. The window audit found no exact cross-partition duplicate in any run.

The validation rule selected update 32 for all five logit fits and the strongest tested ridge penalty for all five hidden fits. The logit-targeted fit improved distributional quality more than fitting the teacher's hidden coordinates on this one checkpoint. This small affine adjustment did not recover its lost free-generation fidelity. Since it modifies existing parameters, no new computation or state allocation is required. Runtime was not remeasured.

![Paired calibration metrics](../evidence/p7-gpt2-norm-calibration/paired.png)

[Raw trials, choices and window audit](../evidence/p7-gpt2-norm-calibration).
