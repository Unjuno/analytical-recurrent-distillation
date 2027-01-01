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
