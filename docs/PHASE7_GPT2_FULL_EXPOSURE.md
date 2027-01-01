# GPT-2 full-weight training window exposure

The [full tied-middle experiment](PHASE7_GPT2_FULL_MIDDLE.md) found a larger training agreement at the higher full-weight learning rate and uncertain test improvement over rank-16 adapters. This follow-up tests whether the amount of distinct training data matters when the full-weight fitting budget is held fixed.

Use seeds 4301–4305, the same six-call anchor and the same two trainable tied middle blocks. Freeze embeddings, output readout and both anchored blocks. Both conditions use AdamW at 0.0001, batch size two, the same soft-target cross entropy plus 0.25 winner hinge, and 72 updates. Draw a 144-window training pool from the official training split. Both conditions use the same randomly ordered first 48 windows in their first 24 updates. The repeated-exposure condition uses two additional reshuffled passes over those windows. The distinct-exposure condition processes the remaining 96 windows once in a random order. The exposure comparison changes the variety and multiplicity of training examples together. It cannot identify which of those two properties explains a difference.

Validation uses 12 separate windows scored every six updates. Verify bitwise equality of the recorded validation metrics through the common first 24 updates. Score both procedures at the predefined terminal step on 24 test windows per seed, with exact repeats removed from the primary aggregate. Report Top-1 teacher agreement and a descriptive paired 95% t interval for distinct minus repeated exposure. A positive lower interval endpoint supports a benefit at this budget. Use validation traces, final full-pool and common-pool agreement, gold token accuracy, candidate recall, distribution error, aligned state error, greedy prefix and cache agreement as diagnostics. The 96 extra windows are training data for distinct exposure and an unexposed training-domain probe for repeated exposure. They are not an independent test. The teacher provides targets and evaluation offline, and the deployed tied student alone performs inference.

Raw audit requirements include the exact schedule and window hashes, a check of initial shared validation trajectories, the deployed parameter count, and logit replay after reinstalling the fitted tensors in a fresh tied model. Fit time excludes teacher-target extraction and terminal training-domain scoring. No inference latency or peak-memory rerun is planned in this exposure-only study.

```bash
for seed in 4301 4302 4303 4304 4305; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_global_trajectory \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
    runs/gpt2-full-exposure-new "$seed" --fixed-step --exposure
done
python -m ard6.verify_gpt2_global_trajectory \
  runs/gpt2-full-exposure-new evidence/p7-gpt2-full-middle \
  --additional-previous evidence/p7-gpt2-multiple-rivals \
  --additional-previous evidence/p7-gpt2-directional-coverage \
  --additional-previous evidence/p7-gpt2-directional-distill \
  --additional-previous evidence/p7-gpt2-global-trajectory \
  --additional-previous evidence/p7-gpt2-checkpoint-control \
  --additional-previous evidence/p7-gpt2-latest-boundary \
  --additional-previous evidence/p7-gpt2-suffix-sensitivity \
  --fixed-step --exposure
```

## Results

All five trials completed. All 144 sampled training windows were distinct within each seed, and train, validation and test window identities were disjoint within every seed. The test sets had zero exact overlaps with each other and with the eight antecedent studies checked. The recorded validation trajectories matched at updates 0, 6, 12, 18 and 24 in all five seeds.

| Metric at update 72 | 48 repeated windows | 144 distinct windows | Distinct minus repeated, paired 95% interval |
|---|---:|---:|---:|
| Test teacher Top-1 | 27.40% | 27.40% | 0.00 pp [−2.08, +2.08] |
| Test corpus token accuracy | 8.65% | 8.96% | +0.31 pp [−0.39, +1.01] |
| Test teacher Top-100 | 83.39% | 83.59% | +0.21 pp [−0.87, +1.29] |
| Test teacher KL (nats/token) | 1.8907 | 1.8622 | −0.0285 [−0.0715, +0.0145] |
| Validation teacher Top-1 | 25.63% | 26.67% | +1.04 pp [−1.96, +4.04] |
| Common 48-window teacher Top-1 | 36.80% | 29.09% | −7.71 pp [−9.56, −5.85] |
| Extra 96-window teacher Top-1 | 28.52% | 31.38% | +2.86 pp [+2.16, +3.57] |

Both arms matched 526 of 1920 teacher decisions on test. The frozen anchor matched 19.53%. Teacher corpus token accuracy was 19.90%, leaving both arms below the accuracy preservation target. Both also missed the 99% agreement target. At the common fork, mean validation Top-1 was 25.31% and mean validation KL was 2.1011. At update 72 validation KL was 1.9665 with repeated exposure and 1.9236 with distinct exposure. Neither arm was evaluated on test at the fork, so the frozen-to-terminal comparison does not isolate the effect of updates after step 24.

The exposure manipulation changed where agreement improved. Repeated exposure favored the common pool and distinct exposure favored the extra pool. The latter difference measures adaptation to additional training examples, not generalization. The held-out Top-1 result does not show improved generalization from broader coverage at this budget. WikiText greedy prefix means were 0.442 and 0.483 tokens, with a paired difference of +0.042 [−0.040, +0.123]. Both hand-written prefix means were 0.44 tokens. Cached and uncached token choices were identical at all 144 WikiText and 30 hand-written prompt positions per seed and condition. The largest cache-to-full logit deviation was 0.000404. Both models retained 67,736,832 unique deployed parameters and two tied middle pairs.

Execution used Linux on AMD EPYC 9V74, Python 3.12.14, PyTorch 2.16.0+cpu, Transformers 4.57.6, float32, eager attention and one PyTorch, OMP and MKL thread per process. Five runs shared a four-CPU quota, CUDA was unavailable and cpufreq readings were unavailable. Mean fit times were 189.2 seconds for repeated and 172.5 seconds for distinct exposure under contention. All seeds fit the repeated arm first, so these timing differences cannot be attributed to window diversity. No deployment latency or memory measurements were repeated.

A competing explanation for the stalled test agreement is the weighting of the direct teacher-winner margin against the soft distribution loss. The next comparison should keep the diverse-window schedule and tied model fixed, vary the existing winner-hinge coefficient, and measure the tradeoff between Top-1, distribution fidelity and greedy generation.

[Raw trials, paired CSV and figures](../evidence/p7-gpt2-full-exposure).

![Validation agreement and KL before and after the common training fork](../evidence/p7-gpt2-full-exposure/exposure-validation.png)
