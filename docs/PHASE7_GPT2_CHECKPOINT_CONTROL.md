# Fixed-horizon confirmation of GPT-2 trajectory supervision

The exploratory [global trajectory study](PHASE7_GPT2_GLOBAL_TRAJECTORY.md) found lower aligned error in five splits, but 17 of 21 additional teacher decisions came from a split whose two arms selected different checkpoints. This follow-up uses fresh split seeds 3601–3605 and compares both objectives at step 24, specified before test results. Separately report the checkpoints chosen by the same validation rule as the earlier experiment. The change in the objective contrast between these two analyses shows sensitivity to model selection. It is not an estimate of a general causal effect of validation selection.

Hold 48 training windows, 12 validation windows, 24 test windows, initialization, minibatch order, 24 AdamW updates and the six-call shared graph fixed. Use the same output loss and, for the trajectory arm, the same four teacher boundaries and normalized MSE term. The primary outcome is the paired teacher Top-1 difference at step 24. Secondary outcomes include Top-100, labeled accuracy, KL, NLL, aligned state error and mean greedy prefix. The validation-selected analysis maximizes validation teacher Top-1 under the initial-KL guard, ties broken by KL and earlier step. The fixed step ignores that guard by design and may fail it. Record fixed and validation-selected outcomes with the same held-out inputs and teacher decisions. No deployment latency or peak-memory benchmark is performed.

Compile each selected checkpoint separately by folding its tied adapters into the six-call graph, verifying shared parameter identity and logit equivalence before and after folding. The teacher is used offline only.

```bash
for seed in 3601 3602 3603 3604 3605; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_global_trajectory \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
    runs/gpt2-checkpoint-control-new "$seed" --fixed-step
done
python -m ard6.verify_gpt2_global_trajectory \
  runs/gpt2-checkpoint-control-new evidence/p7-gpt2-global-trajectory --fixed-step
```

## Results on five fresh splits

The overlap audit found zero shared window identities with the earlier test set and zero train/validation/test overlap within this study. Intervals below are descriptive paired 95% t intervals over five splits.

| Evaluation | Output only | With trajectory loss | Paired difference (95% interval) |
|---|---:|---:|---:|
| Teacher Top-1 at step 24 | 24.22% | 24.43% | +0.21 pp [−0.37, +0.79] |
| Teacher Top-1 at validation-selected steps | 23.33% | 23.70% | +0.36 pp [−0.34, +1.07] |
| Trajectory normalized MSE at step 24 | | | −0.00148 [−0.00230, −0.00067] |
| Teacher KL at step 24 | | | −0.00066 [−0.00222, +0.00091] |

The initial-KL guard passed at step 24 for both objectives across all five splits. Validation chose steps 0, 0, 3, 18 and 21 for output-only training and steps 0, 0, 3, 18 and 24 with the trajectory term. The selected-minus-fixed change in the paired Top-1 effect was +0.16 pp [−0.72, +1.03]. WikiText greedy prefix differences were zero in both comparisons. The fixed-step hand-written prompt difference was +0.12 tokens [−0.10, +0.34]. Cached and uncached token choices agreed at every measured position for both comparisons, including 144 WikiText positions and 30 hand-written prompt positions per seed and condition.

The held-out aligned state error fell under a matched update budget. Top-1 and greedy generation fidelity remain unresolved. One competing hypothesis is that averaging four boundary errors allocates training effort to states with little effect on final decisions. A matched-budget ablation retaining only the latest aligned boundary would test whether signal placement changes final-logit fidelity. This experiment covers one anchor, one loss weight, one optimizer horizon and short contexts.

[Raw JSON, paired tables and figure](../evidence/p7-gpt2-checkpoint-control).

![Paired trajectory supervision results](../evidence/p7-gpt2-checkpoint-control/trajectory.png)
