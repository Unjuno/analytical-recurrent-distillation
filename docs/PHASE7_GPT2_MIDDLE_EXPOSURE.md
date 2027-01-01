# Factorial exposure test for shared GPT-2 middle updates

Test whether a larger training pool or more optimizer updates improve the rank-16 shared-middle correction at the same six-call inference shape. Use new WikiText-2 split seeds 3101–3105. Sample 128 official training windows, with the first 32 providing the smaller pool. Keep 12 official validation and 24 official test windows. Fit the same zero-effective-initialized, 393,216-parameter middle correction used in the [placement study](PHASE7_GPT2_UPDATE_PLACEMENT.md). Use the same cross-entropy plus winner hinge, AdamW learning rate 0.001 without decay and two windows per update.

Each pool uses a 24-update trajectory. The 12- and 24-update arms select from the respective prefixes of that trajectory. Sample windows uniformly with replacement, with the same RNG seed for each pool. Record actual distinct windows drawn and those seen before the selected checkpoint. The large pool is not fully traversed. Teacher labels are computed only for windows drawn by either trajectory. At steps divisible by three, retain validation candidates with KL no worse than the initial score, then maximize teacher Top-1 with lower KL and earlier checkpoint as tie breakers. Verify folding equivalence and shared parameter identity before evaluating the selected checkpoints.

The primary outcome is teacher Top-1. Compute the paired pool-size effect at each update budget and the step-budget effect at each pool size. Their difference in differences is the interaction. Also report teacher Top-100, corpus accuracy and NLL, KL, and greedy prefix on 24 corpus and five fixed hand-written examples. The hypothesis is that broader exposure and repeated optimization improve output fidelity with no additional inference work. A competing outcome is that the frozen backbone and low-rank shared parameterization limit fidelity within these budgets. The descriptive paired intervals use five splits around one starting checkpoint. No new deployment-time or peak-memory tests are run.

```bash
for seed in 3101 3102 3103 3104 3105; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_middle_exposure \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
    runs/gpt2-middle-exposure-new "$seed"
done
python -m ard6.verify_gpt2_middle_exposure \
  runs/gpt2-middle-exposure-new evidence/p7-gpt2-update-placement
```

## Results

| Training pool | Update budget | Distinct windows drawn | Teacher Top-1 | Teacher Top-100 | Teacher KL | WikiText greedy prefix | Hand-written greedy prefix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen student | 0 | 0 | 22.55% | 78.44% | 2.273 | 0.217 | 1.00 |
| 32 | 12 | 17.2 | 23.70% | 80.94% | 2.115 | 0.350 | 0.72 |
| 32 | 24 | 25.8 | 26.09% | 82.29% | 2.014 | 0.433 | 0.40 |
| 128 | 12 | 21.4 | 26.09% | 82.08% | 2.076 | 0.367 | 0.80 |
| 128 | 24 | 41.2 | 26.46% | 82.55% | 2.003 | 0.450 | 0.44 |

Extending the update horizon changed teacher Top-1 by +2.40 pp on the smaller pool (descriptive paired 95% interval −0.69 to +5.48 pp) and +0.36 pp on the larger pool (−2.51 to +3.24 pp). Enlarging the pool changed Top-1 by +2.40 pp at 12 updates (−0.54 to +5.34 pp) and +0.36 pp at 24 updates (−3.68 to +4.41 pp). The interaction was −2.03 pp (−7.90 to +3.84 pp). These intervals do not establish an independent Top-1 gain from either factor at these scales. The larger pool at 24 updates had the highest observed mean and was still far below 99%. That selected arm saw a mean of 36.2 distinct training windows before checkpoint selection.

Extending updates at pool 128 reduced teacher KL on every split, by a mean 0.073 nats/token (paired interval −0.141 to −0.005). The hand-written mean prefix fell at the longer budget in both pools. The WikiText mean prefix went up by 0.083 tokens in each pool, with paired intervals spanning zero. Hand-written prompts repeat across five fits, so those observations do not measure variation across a broader prompt population.

All 870 cached/full Top-1 comparisons agreed within every arm. The largest cache/full logit difference was 1.75e−4. Folded middle updates preserved shared parameter identity. The longer trajectories took 65.0–80.1 seconds per pool per seed under concurrent CPU load, excluding teacher preparation and test evaluation. No exact test window repeated across the five splits, and one overlapped the placement study's test sets. The study does not establish that exposing the full 128-window pool or optimizing beyond 24 updates would have the same effect.

![Paired exposure effects by candidate pool](../evidence/p7-gpt2-middle-exposure/exposure.png)

[Raw draws, checkpoint choices, token decisions and paired effects](../evidence/p7-gpt2-middle-exposure).
