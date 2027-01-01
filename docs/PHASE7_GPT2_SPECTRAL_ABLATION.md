# Folded GPT-2 adapter direction ablation

Take the frozen anchored six-call seed-1701 models trained with adapter ranks 16 and 64. Let W₀ be each shared matrix in the common teacher-averaged initialization and W the trained matrix. Decompose W − W₀ with double-precision SVD and set W to the sum of W₀ and the first k singular directions of the change, with k = 0, 1, 2, 8, 32 or full. All six calls, parameter storage, per-call caches, endpoints, embedding and head remain in place. Both recurrent applications use the same edited matrix. This is an offline diagnostic, with no additional fitting or variant selection. It is not a low-rank inference kernel or a resource benchmark.

The hypothesis is that spectral concentration in the learned update means that a few directions recover the functional effect. The competing hypothesis is that the low-energy tail contributes to token decisions indirectly through the composed nonlinear blocks. Use five groups of 16 exact-disjoint test windows from the official test split, excluding the five original 24-window sets. Report teacher agreement, original-checkpoint agreement, NLL, KL and energy by matrix. For k = 1, 8 and full, additionally record six greedy steps on five fixed prompts and cache/full consistency. The evaluation windows and prompts are repeated across variants. Each training rank supplies only one learned checkpoint, so input variation is not training-seed variation.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_spectral_ablation \
  runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
  runs/gpt2-adapter-rank/1701-rank64.pt runs/gpt2-spectral-ablation/trials.json
python -m ard6.verify_gpt2_spectral_ablation runs/gpt2-spectral-ablation/trials.json
```

[Starting model and training sources](PHASE7_GPT2_DISTILL.md), [rank-16 checkpoint](PHASE7_GPT2_BUDGET.md) and [rank-64 checkpoint](PHASE7_GPT2_ADAPTER_RANK.md).

The paired table includes mean, range and descriptive 95% t intervals for changes from each corresponding full checkpoint. These intervals describe variation across five evaluation sets for the same fitted weights. The zero-direction arm is the shared initialization for the adapted matrices. Non-adapted tensors are the checkpoint's own tensors in every arm. SVD changes are computed for the eight unique matrices and then written to their existing aliased copies once.

## Results

| Training rank | Update directions kept | Mean matrix energy kept | Teacher Top-1 | Full checkpoint Top-1 agreement |
|---|---:|---:|---:|---:|
| 16 | 0 | 0% | 15.47% | 30.70% |
| 16 | 1 | 88.99% | 15.31% | 54.61% |
| 16 | 2 | 97.86% | 23.52% | 81.80% |
| 16 | 8 | 99.85% | 23.75% | 99.06% |
| 16 | Full | 100% | 23.83% | 100% |
| 64 | 0 | 0% | 15.47% | 25.00% |
| 64 | 1 | 92.56% | 15.39% | 39.92% |
| 64 | 2 | 98.75% | 24.06% | 70.70% |
| 64 | 8 | 99.91% | 24.77% | 98.13% |
| 64 | Full | 100% | 24.61% | 100% |

The direction with the largest singular value retained roughly nine tenths of the matrix energy while losing nearly all of the improvement in teacher agreement over removing the entire update. Retaining two directions recovered most of the aggregate teacher agreement but still changed 18.20% and 29.30% of tokens relative to the full rank-16 and rank-64 checkpoints. This is why a full-checkpoint agreement column accompanies the teacher metric. Eight directions preserved nearly all measured decisions. Average teacher-matching greedy prefixes were 0.4 tokens with one direction and 1.0 with eight or with the full updates for both training ranks. These short-generation checks do not establish trajectory equivalence. Cache/full checks for the measured configurations remained internally consistent.

The SVD operation on the learned update is post-training. A result about truncation need not hold for models trained from scratch at the corresponding rank. Inference remained dense, with identical parameter counts and six calls.

![Spectral truncation fidelity](../evidence/p7-gpt2-spectral-ablation/spectral-ablation.png)

[Raw trials, spectral retention and paired intervals](../evidence/p7-gpt2-spectral-ablation).
