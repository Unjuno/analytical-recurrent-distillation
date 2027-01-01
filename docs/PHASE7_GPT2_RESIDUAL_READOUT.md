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
