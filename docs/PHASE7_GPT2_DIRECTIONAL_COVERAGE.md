# GPT-2 directional coverage and learning curves

The [train-only projection experiment](PHASE7_GPT2_DIRECTIONAL_DISTILL.md) found uncertain teacher Top-1 effects. It recorded the initial gradient calibration and terminal logits. This study measures whether the adapted shared states actually approach their supervised projections on training and validation windows.

Use seeds 4001–4005, the same six-call frozen anchor, 48 training windows, 12 validation windows and 24 test windows per seed. Keep the two tied rank-16 adapter pairs, their initialization, the output loss, minibatches and all 24 AdamW updates fixed. Compare the previous last-position projection with the mean of four margin projections at token positions 4, 8, 12 and 16. At each position use the frozen student suffix gradient of the teacher-winner versus strongest other student token margin. Normalize each gradient across all prefix positions and channels. Calibrate each objective to the same mean starting call-5 NMSE on training data and apply auxiliary coefficient 0.25. The calibration matches scalar loss magnitudes, so gradient strength and direction may differ. There is no plain state MSE training arm in this comparison.

Record both last-position and four-position mean squared projection errors at updates 0, 12 and 24. Compute frozen validation gradients solely for scoring, never for training, normalization or checkpoint selection. Each split's learning ratios use its own anchor projection errors as denominators. Report whether the final training and validation ratios fell below one using paired seed-level 95% t intervals on the ratios. A train-only decrease is evidence of a transfer gap under this protocol. If training error remains near one, optimization remains a competing explanation. The primary deployment contrast is the all-position teacher Top-1 difference at update 24. A positive lower 95% interval endpoint supports broader supervision. Last-position agreement, token accuracy, KL, candidate recall, state error, greedy prefix and cache agreement are secondary. Test inference uses only the folded student.

For a decision at position p, the causal suffix cannot use later states. The computation checks that the gradient with respect to every subsequent position is zero. Four projections of the state residual produce a positive semidefinite quadratic penalty of rank at most four. Linear dependence or negligible calibration support can limit these directions. Projection accuracy and token ranking are measured separately.

```bash
for seed in 4001 4002 4003 4004 4005; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_global_trajectory \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
    runs/gpt2-directional-coverage-new "$seed" --fixed-step --coverage
done
python -m ard6.verify_gpt2_global_trajectory \
  runs/gpt2-directional-coverage-new evidence/p7-gpt2-directional-distill \
  --additional-previous evidence/p7-gpt2-global-trajectory \
  --additional-previous evidence/p7-gpt2-checkpoint-control \
  --additional-previous evidence/p7-gpt2-latest-boundary \
  --additional-previous evidence/p7-gpt2-suffix-sensitivity \
  --fixed-step --coverage
```

## Results

The five CPU trials completed. The initial aggregate audit rejected one repeated exact test window. Seed 4004 contained a window already drawn by seed 4003. No test windows matched the earlier studies and no train, validation or test overlap appeared within any trial. Both raw runs are preserved. For the primary Top-1 analysis, ground-truth accuracy and Top-100, retain the window at its first occurrence in seed order. This leaves 119 distinct windows and gives seed 4004 a denominator of 368 tokens instead of 384. Repeating Top-1 with all 120 windows gives the same paired difference and interval to the reported precision. KL, state error and generation aggregates are from the original full windows.

### Projection learning

Ratios below divide errors by their respective frozen-anchor errors. Intervals describe five-seed variation at update 24.

| Supervised positions | Train, targeted projection | Validation, targeted projection |
|---|---:|---:|
| Last only | 0.812 [0.786, 0.839] | 0.818 [0.776, 0.860] |
| Four positions | 0.812 [0.786, 0.838] | 0.810 [0.777, 0.844] |

Learning curves declined by update 12 on both splits. At update 24 the reduction in the measured projection error transferred to validation. Because both arms received the output objective, this experiment does not isolate how much of the reduction came from the auxiliary projection itself.

### Teacher-free inference

| Metric | Last only | Four positions | Four minus last, 95% paired interval |
|---|---:|---:|---:|
| Teacher Top-1, all positions | 24.33% | 24.79% | +0.47 pp [−0.15, +1.09] |
| Teacher Top-1, last position | 23.59% | 24.42% | +0.83 pp [−1.48, +3.15] |
| Corpus token accuracy | 7.41% | 7.31% | −0.11 pp [−0.29, +0.07] |
| Teacher KL (nats/token) | 2.08128 | 2.08105 | −0.00023 [−0.00200, +0.00154] |
| WikiText greedy prefix (tokens) | 0.342 | 0.333 | −0.008 [−0.031, +0.015] |

Teacher corpus token accuracy was 19.97%. Both student arms miss the target of no more than 0.5 pp accuracy loss and the 99% teacher agreement target. Hand-written prompt prefix was 0.32 tokens for both arms. Cached and uncached token choices agreed at all 144 WikiText and 30 hand-written prompt positions per seed and condition. The maximum absolute logit discrepancy was 0.000145.

Linux CPU on AMD EPYC 9V74, Python 3.12.14, PyTorch 2.16.0+cpu, Transformers 4.57.6, float32 and eager attention. Five concurrent processes used one PyTorch, OMP and MKL thread each under a four-CPU quota. CPU frequency was unavailable through cpufreq and CUDA was unavailable. Training and validation gradient precomputation averaged 46.7 and 14.0 seconds per split. Mean fitting times, including in-fit monitoring, were 92.2 and 109.4 seconds under contention. This study did not time deployed inference.

The measured state projection can improve on validation while the full-vocabulary decision remains difficult. The projections model a single rival chosen at the original anchor. They leave errors against other plausible contenders uncontrolled. A matched test with multiple rivals per chosen position and an output-only control would separate broader margin coverage from improvements already induced by the shared output loss.

[Raw trials, paired summaries and figures](../evidence/p7-gpt2-directional-coverage).

![Projected state error during fitting and validation](../evidence/p7-gpt2-directional-coverage/projection-learning.png)
