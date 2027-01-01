# GPT-2 full tied-middle adaptation

The [multiple-rival experiment](PHASE7_GPT2_MULTIPLE_RIVALS.md) found no incremental held-out decision gain from the tested auxiliary losses. One competing explanation is that rank-16 adapters constrain which corrections can be learned. This comparison expands the set of trainable middle weights while retaining the same shared six-call inference topology. It does not relax parameter tying or update the first or last anchored block, embeddings, final LayerNorm or readout.

Use seeds 4201–4205, 48 training windows, 12 validation windows and 24 test windows per seed, the same starting checkpoint, common minibatches of two and 24 AdamW updates. All fitted arms use teacher soft-target cross entropy and the existing 0.25 winner hinge term. The comparator updates the tied rank-16 factors at learning rate 0.001 and folds them after fitting. The two full-weight arms update every parameter of both tied middle blocks, at 0.00003 and 0.0001. Both rates are fixed in advance. The lower-rate full update is the primary contrast with adapters. The higher-rate arm probes step-size sensitivity and is reported separately. Learning rates differ with parameterization, so the primary contrast tests complete fitting procedures. The larger optimizer state and offline training cost are allowed. Model calls, shared parameter identity, tensor shapes and parameter count must match after fitting.

Evaluate the predeclared terminal step on each arm. Record train and validation teacher agreement and KL, test Top-1, actual token accuracy, Top-100 recall, KL, NLL, aligned state error, greedy prefixes, cache agreement and fit time. Independence checks use the official split and remove any repeated exact windows from the primary test aggregate. Retain all raw trials. An increase in train agreement alone is evidence of greater fit, with uncertain transfer. A paired 95% t interval above zero for held-out teacher Top-1 supports benefit at the tested budget. Validation traces are diagnostic and never select the terminal step. The deployed inference graph is the same across conditions. This experiment does not rerun latency or peak-memory measurements.

The training parameter counts are 393,216 for rank-16 adaptation and 14,175,744 for the full update. The two trainable full blocks are invoked twice each. Gradients from the two uses accumulate into the same parameter object and each tensor appears only once in the optimizer. Both arms must pass a fresh model rebuild with terminal tensors and validation-logit replay.

```bash
for seed in 4201 4202 4203 4204 4205; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_global_trajectory \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
    runs/gpt2-full-middle-new "$seed" --fixed-step --full-middle
done
python -m ard6.verify_gpt2_global_trajectory \
  runs/gpt2-full-middle-new evidence/p7-gpt2-multiple-rivals \
  --additional-previous evidence/p7-gpt2-directional-coverage \
  --additional-previous evidence/p7-gpt2-directional-distill \
  --additional-previous evidence/p7-gpt2-global-trajectory \
  --additional-previous evidence/p7-gpt2-checkpoint-control \
  --additional-previous evidence/p7-gpt2-latest-boundary \
  --additional-previous evidence/p7-gpt2-suffix-sensitivity \
  --fixed-step --full-middle
```
