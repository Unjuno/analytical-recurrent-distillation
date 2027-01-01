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
