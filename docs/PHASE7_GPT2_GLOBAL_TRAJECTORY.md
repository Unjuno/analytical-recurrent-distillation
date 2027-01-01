# Intermediate targets during global shared-middle training

The frozen starting model is the anchored six-call GPT-2 student. Train rank-16 corrections on the four projections of each of its two shared middle pairs, for 393,216 trainable parameters. Compare global teacher-distribution and winner-hinge supervision against the same output loss plus an intermediate-state term. Use 24 AdamW updates with two windows per batch at learning rate 0.001, no decay, equal zero-effective initialization, and a shared permutation of 48 training windows. Select checkpoints by validation Top-1 under a KL guard relative to step zero, breaking ties by lower KL and earlier step.

Align the residual states after student calls 2, 3, 4 and 5 with teacher blocks 4, 6, 9 and 11, using the [anchored stage boundaries](PHASE7_GPT2_ANCHOR6.md). Each residual is the hidden state before the next block, prior to the output LayerNorm. For boundary j, divide mean squared error by the corresponding teacher state's mean squared magnitude on the training partition. Average the four ratios and add that mean with weight 0.25 to the output loss. The positive floor at 1e−8 handles an all-zero target scale. This fixes relative units across boundaries without fitting a separate projection. Report the same normalized error on test using the training scales. The extra term affects training only.

The hypothesis is that aligned gradients encourage the shared student transform to fit each of its distinct uses, which can improve held-out rank fidelity. An alternative is that the preassigned boundaries are too restrictive: improved intermediate fit may not translate to teacher decisions. Evaluate seeds 3501–3505 with 48 official WikiText-2 training, 12 validation and 24 test windows. Report paired teacher Top-1, candidate coverage, KL/NLL, labeled accuracy, aligned errors and free-generation prefix. Verify folding and shared weight identity, and cached/full internal agreement. Teacher calls are offline; the middle corrections are folded into the original six-call graph. No deployment timing or peak-memory measurement is made.

```bash
for seed in 3501 3502 3503 3504 3505; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_global_trajectory \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
    runs/gpt2-global-trajectory-new "$seed"
done
python -m ard6.verify_gpt2_global_trajectory \
  runs/gpt2-global-trajectory-new evidence/p7-gpt2-token-weighting
```

## Results

| Supervision | Teacher Top-1 | Teacher in Top-100 | Teacher KL | Aligned state NMSE | WikiText greedy prefix | Hand-written greedy prefix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 20.21% | 76.98% | 2.329 | 0.18689 | 0.200 | 1.00 |
| Output only | 24.58% | 80.16% | 2.098 | 0.18449 | 0.317 | 0.64 |
| Output and trajectory | 25.68% | 80.99% | 2.053 | 0.18240 | 0.358 | 0.56 |

Adding trajectory supervision lowered the aligned state error in every split. The mean paired NMSE decrease was 0.00208 (descriptive paired 95% interval 0.00163–0.00254). Teacher Top-1 changed by +1.09 pp (−1.25 to +3.44 pp), Top-100 by +0.83 pp (−0.94 to +2.61 pp), and teacher KL by −0.046 (−0.172 to +0.081). Of the 21 additional matched test decisions, 17 came from seed 3505, where the output-only arm selected step zero and the trajectory arm selected step 12. The other four pairs each selected step 24 and improved by four decisions in total. This post hoc decomposition distinguishes the benefit of having a feasible later checkpoint on one split from a robust effect at the same selected step. The Top-1 target of 99% remains unmet.

Greedy-prefix differences relative to output-only were +0.042 tokens on WikiText (−0.048 to +0.131) and −0.08 on the five fixed hand-written prompts (−0.30 to +0.14). The 870 cached/full Top-1 decisions agreed within every arm. Maximum absolute cache/full error was 1.38e−4. There were no exact test-window duplicates across seeds or overlap with the preceding token-weighting study. Concurrent single-thread CPU fit times ranged from 46.7 to 70.4 seconds across the trained arms and exclude teacher preparation. These times do not isolate the auxiliary computation overhead.

![Aligned state errors and paired teacher Top-1](../evidence/p7-gpt2-global-trajectory/trajectory.png)

[Raw validation trajectories, aligned errors and paired outcomes](../evidence/p7-gpt2-global-trajectory).
