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
