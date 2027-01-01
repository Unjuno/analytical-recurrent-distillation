# Factorial exposure test for shared GPT-2 middle updates

Test whether a larger training pool or more optimizer updates improve the rank-16 shared-middle correction at the same six-call inference shape. Use new WikiText-2 split seeds 3101–3105. Sample 128 official training windows, with the first 32 providing the smaller pool. Keep 12 official validation and 24 official test windows. Fit the same zero-effective-initialized, 393,216-parameter middle correction used in the [placement study](PHASE7_GPT2_UPDATE_PLACEMENT.md). Use the same cross-entropy plus winner hinge, AdamW learning rate 0.001 without decay and two windows per update.

Each pool uses a 24-update trajectory. The 12- and 24-update arms select from the respective prefixes of that trajectory. Sample windows uniformly with replacement, with the same RNG seed for each pool. Record actual distinct windows drawn and those seen before the selected checkpoint. The large pool is not fully traversed. Teacher labels are computed only for windows drawn by either trajectory. At steps divisible by three, retain validation candidates with KL no worse than the initial score, then maximize teacher Top-1 with lower KL and earlier checkpoint as tie breakers. Verify folding equivalence and shared parameter identity before evaluating the selected checkpoints.

The primary outcome is teacher Top-1. Compute the paired pool-size effect at each update budget and the step-budget effect at each pool size. Their difference in differences is the interaction. Also report teacher Top-100, corpus accuracy and NLL, KL, and greedy prefix on 24 corpus and five fixed hand-written examples. The hypothesis is that broader exposure and repeated optimization improve output fidelity with no additional inference work. A competing outcome is that the frozen backbone and low-rank shared parameterization limit fidelity within these budgets. The descriptive paired intervals use five splits around one starting checkpoint. No new deployment-time or peak-memory tests are run.

```bash
for seed in 3101 3102 3103 3104 3105; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_middle_exposure \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
    runs/gpt2-middle-exposure-new "$seed"
done
python -m ard6.verify_gpt2_middle_exposure \
  runs/gpt2-middle-exposure-new evidence/p7-gpt2-update-placement
```
