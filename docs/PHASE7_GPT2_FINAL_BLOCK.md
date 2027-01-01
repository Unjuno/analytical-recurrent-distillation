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

Use a lower held-out KL and NLL as evidence of better distribution fit. Assess teacher Top-1 and greedy prefix separately with paired differences. The five prompts are held fixed across all five splits, so prefix intervals describe variation across calibration fits on these prompts.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.verify_gpt2_final_block \
  runs/gpt2-final-block-new evidence/p7-gpt2-norm-calibration \
  --audit-checkpoint runs/gpt2-budget/1701-anchor6-48.pt runs/gpt2-final-block/1901.pt
```

## Results

| Calibration | Teacher Top-1 | Next-token NLL | Teacher KL | Mean matching greedy prefix |
| --- | ---: | ---: | ---: | ---: |
| LayerNorm only | 22.92% | 7.307 | 2.170 | 0.96 |
| Last block and LayerNorm | 25.57% | 7.151 | 2.035 | 0.36 |

Teacher Top-1 increased in all five splits. The mean paired increase was 2.66 percentage points (descriptive paired 95% t interval −0.31 to +5.62 pp). NLL fell by 0.156 nats/token (−0.247 to −0.066) and KL fell by 0.136 nats/token (−0.164 to −0.108). Mean matching prefix decreased by 0.60 tokens (−0.78 to −0.42), and no jointly calibrated run matched more than one token on any tested prompt. The improvement in teacher-forced metrics supports some recoverable signal at the final block. The generation result shows that this training objective remains inadequate for preserving greedy continuations. Teacher Top-1 also remains below 99%.

All 150 tested cached decisions matched full recomputation for each condition. The joint variant's largest absolute cached/full logit difference was 2.59e−4. The seed-1901 checkpoint audit verifies that only the four intended matrices and the two LayerNorm tensors changed. Both deployed models retain 67,736,832 parameters. Training used 198,144 parameters for the joint condition and 1,536 for the LayerNorm control. The joint fit took 51.2–63.6 seconds per split in parallel one-thread CPU jobs on AMD EPYC 9V74, PyTorch 2.16.0+cpu, Transformers 4.57.6, float32 eager attention. These are fit wall times under concurrent load.

[Per-seed data and paired summary](../evidence/p7-gpt2-final-block).
