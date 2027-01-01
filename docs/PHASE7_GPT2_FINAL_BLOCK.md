# GPT-2 final-block calibration

Compare the previous final LayerNorm logit calibration with joint calibration of that same LayerNorm and low-rank updates on the last block. Keep the same starting anchored six-call checkpoint, the five calibration/test splits 1901–1905, teacher targets, batch size four, AdamW without weight decay and learning rate 0.003, 32 global updates and validation KL checkpoint rule. The last block remains a single invocation. Use rank-16 corrections on its attention QKV and output matrices and FFN expansion and contraction matrices. Everything before the last block and the tied embedding/readout stay frozen. Cache the input to the last block on the calibration splits. Check that its isolated forward reproduces the unmodified complete model's logits before fitting. Fold the learned corrections into its existing matrices and check numerical equivalence before evaluation. No sequence length, KV dimension, deployed parameter count or inference depth changes.

The hypothesis is that adapting the last nonlinear transformation can correct errors the LayerNorm alone cannot. The alternative is that upstream compression has already discarded the information needed to preserve teacher choices. Use identical original test windows and fixed six-token generation tests. The five seeds vary calibration and test windows around a single frozen recurrent checkpoint. The comparison changes trainable capacity and gradient computation; it does not equalize offline FLOPs. No deployment timing is performed because inference structure is unchanged.

```bash
for seed in 1901 1902 1903 1904 1905; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_final_block \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
    runs/gpt2-final-block-new "$seed"
done
```

Add `--save runs/gpt2-final-block/1901.pt` in a fresh output directory to regenerate the audited seed-1901 checkpoint. [Prior LayerNorm-only protocol](PHASE7_GPT2_NORM_CALIBRATION.md) and [source revisions](PHASE7_GPT2_DISTILL.md).
