# GPT-2 full-weight training window exposure

The [full tied-middle experiment](PHASE7_GPT2_FULL_MIDDLE.md) found a larger training agreement at the higher full-weight learning rate and uncertain test improvement over rank-16 adapters. This follow-up tests whether the amount of distinct training data matters when the full-weight fitting budget is held fixed.

Use seeds 4301–4305, the same six-call anchor and the same two trainable tied middle blocks. Freeze embeddings, output readout and both anchored blocks. Both conditions use AdamW at 0.0001, batch size two, the same soft-target cross entropy plus 0.25 winner hinge, and 72 updates. Draw a 144-window training pool from the official training split. Both conditions use the same randomly ordered first 48 windows in their first 24 updates. The repeated-exposure condition uses two additional reshuffled passes over those windows. The distinct-exposure condition processes the remaining 96 windows once in a random order. The exposure comparison changes the variety and multiplicity of training examples together. It cannot identify which of those two properties explains a difference.

Validation uses 12 separate windows scored every six updates. Verify bitwise equality of the recorded validation metrics through the common first 24 updates. Score both procedures at the predefined terminal step on 24 test windows per seed, with exact repeats removed from the primary aggregate. Report Top-1 teacher agreement and a descriptive paired 95% t interval for distinct minus repeated exposure. A positive lower interval endpoint supports a benefit at this budget. Use validation traces, final full-pool and common-pool agreement, gold token accuracy, candidate recall, distribution error, aligned state error, greedy prefix and cache agreement as diagnostics. The 96 extra windows are training data for distinct exposure and an unexposed training-domain probe for repeated exposure. They are not an independent test. The teacher provides targets and evaluation offline, and the deployed tied student alone performs inference.

Raw audit requirements include the exact schedule and window hashes, a check of initial shared validation trajectories, the deployed parameter count, and logit replay after reinstalling the fitted tensors in a fresh tied model. Fit time excludes teacher-target extraction and terminal training-domain scoring. No inference latency or peak-memory rerun is planned in this exposure-only study.

```bash
for seed in 4301 4302 4303 4304 4305; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_global_trajectory \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
    runs/gpt2-full-exposure-new "$seed" --fixed-step --exposure
done
python -m ard6.verify_gpt2_global_trajectory \
  runs/gpt2-full-exposure-new evidence/p7-gpt2-full-middle \
  --additional-previous evidence/p7-gpt2-multiple-rivals \
  --additional-previous evidence/p7-gpt2-directional-coverage \
  --additional-previous evidence/p7-gpt2-directional-distill \
  --additional-previous evidence/p7-gpt2-global-trajectory \
  --additional-previous evidence/p7-gpt2-checkpoint-control \
  --additional-previous evidence/p7-gpt2-latest-boundary \
  --additional-previous evidence/p7-gpt2-suffix-sensitivity \
  --fixed-step --exposure
```
