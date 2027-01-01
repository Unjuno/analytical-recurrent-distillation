# Residual affine readouts for GPT-2

Preserve the frozen six-call recurrent student and its final state h6. Fit an affine map using the normalized state after call 3 or the final state after call 6 as input. The target is the teacher final state minus h6. Add the predicted correction to h6 with scalar gain α, then apply the original tied vocabulary projection. The same 590,592 affine weights and biases are allowed in both arms. If α is zero, evaluation uses the original readout. Each fitted nonzero arm uses one extra affine map and no extra vocabulary projection. The call-3 arm also retains and normalizes an intermediate state. All six block calls and cache slots remain.

Select the ridge penalty from 0.01, 0.1, 1 and 10 using official validation hidden-state MSE as in the [affine probe](PHASE7_GPT2_STATE_PROBES.md). Then select α from 0, 0.125, 0.25, 0.5 and 1 on the same validation split. Reject α values whose teacher Top-100 coverage is lower than the original on validation. Among feasible values maximize the number of teacher Top-1 matches, breaking ties by lower teacher KL and then lower gain. This is a finite validation rule. It does not guarantee candidate retention on unseen data.

The hypothesis is that partial residual correction can recover missing candidates while losing fewer existing candidates than replacing the readout. The competing hypothesis is that a fitted correction shifts existing near-ties in ways that offset its candidate gains. The primary outcomes are net teacher Top-100 coverage and Top-1. Also record conditional recovery, retention, Next-token accuracy and NLL, KL, and greedy prefix and cache consistency over five fixed prompts. Use new window seeds 2301–2305 with 64 training, 12 validation and 24 test windows in their official partitions. Compare both source states on identical windows. The isolated scoring and inference hooks are compared for equivalence. The teacher is present only for offline labels and comparisons.

```bash
for seed in 2301 2302 2303 2304 2305; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_residual_readout \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
    runs/gpt2-residual-readout-new "$seed"
done
python -m ard6.verify_gpt2_residual_readout \
  runs/gpt2-residual-readout-new evidence/p7-gpt2-state-probes
```

This test does not remeasure resource usage. The cache comparison and the frozen teacher checkpoint retain their existing definitions. [Original checkpoint reproduction](PHASE7_GPT2_BUDGET.md).

## Results

| Readout | Teacher Top-1 | Teacher Top-100 | Corpus accuracy | Missing candidates recovered into Top-100 | Mean matching greedy prefix |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | 21.72% | 77.03% | 4.38% | 0% | 1.00 |
| Call-3 residual | 25.68% | 81.15% | 5.99% | 28.09% | 0.48 |
| Final-state residual | 25.78% | 80.21% | 5.73% | 24.43% | 0.56 |

Relative to the frozen model, call-3 residual improved Top-1 by +3.96 pp (descriptive paired 95% t interval +2.74 to +5.18 pp) and Top-100 by +4.11 pp (+1.51 to +6.72 pp). Final-state residual improved those metrics by +4.06 pp (+2.57 to +5.55 pp) and +3.18 pp (+2.07 to +4.28 pp). Call 3 compared with the equal-capacity final-state correction changed overall Top-1 by −0.10 pp (−1.06 to +0.86 pp) and Top-100 by +0.94 pp (−0.97 to +2.84 pp). No recovered baseline-missing token reached first place. Conditional retention of existing Top-100 candidates was 97.06% for call 3 and 96.88% for the final-state correction.

Teacher KL fell from 2.393 to 1.999 and 2.014 nats/token respectively. NLL fell from 7.592 to 7.124 and 7.117. Free generation regressed by 0.52 tokens (−0.74 to −0.30) and 0.44 tokens (−0.76 to −0.12) on the same fixed prompts. The validation rule generally selected the full fitted correction, with α equal to 1 in nine of ten fits and 0.5 for call 3 on seed 2304. No fit preserved the frozen model's mean greedy prefix. Teacher Top-1 remained far below 99%.

Each arm matched all 150 cached/full decisions internally. The largest absolute cached/full discrepancy among the three arms was 1.91e−4. The test windows had no exact duplicates within this study. One window overlapped the preceding probe study's test set. No train, validation or test windows matched across partitions within a fit. Measurements use one starting checkpoint on CPU and fixed repeated prompts. [Raw trials, validation traces and paired summaries](../evidence/p7-gpt2-residual-readout).
