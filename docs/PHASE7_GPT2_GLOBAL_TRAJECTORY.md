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
