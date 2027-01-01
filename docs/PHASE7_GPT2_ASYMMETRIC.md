# GPT-2 asymmetric allocation of the six-call budget

Reallocate compression across the two middle shared pairs. The anchored control matches five teacher blocks with each pair. The asymmetric student matches four early teacher blocks with its first pair and six later blocks with its second pair. Both retain the teacher's original first and last blocks as frozen endpoints, with six calls and four unique blocks. Initialize each middle pair from the mean of its assigned teacher blocks. The asymmetric local state indices are (1, 3, 5, 8, 11), versus (1, 4, 6, 9, 11) for the control. As a result both the initialization and local target state mapping change. This comparison tests the complete allocation, not either component in isolation.

Use the same WikiText-2 training, validation and test windows and seeds 1701–1705 as the anchored six-call 48-update study. Keep local 24 steps per pair, global 48 updates, the optimizer, ranks, teacher losses and checkpoint rule fixed. The earlier span-restoration diagnostic motivated protecting the early span at the expense of later compression. It did not establish that earlier operations could be preserved through retraining under the same fixed budget. Evaluate the fixed teacher prompts and held-out windows. Additionally compare both actual seed-1701 checkpoints on exact-disjoint evaluation windows and inspect final hidden-state error. This secondary check varies test inputs while holding one fitted model pair fixed.

```bash
for seed in 1701 1702 1703 1704 1705; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_choice \
    runs/gpt2-source runs/wikitext2 runs/gpt2-asymmetric-new "$seed" \
    --calls 6 --anchored --steps 48 --early-span 4
done
```

Add `--weights runs/gpt2-asymmetric/1701-early4.pt` for the seed-1701 reload audit. The model and corpus are pinned in [the local distillation protocol](PHASE7_GPT2_DISTILL.md). The matched control is [the 48-update student](PHASE7_GPT2_BUDGET.md). The fixed-weight motivation is in [the span restoration diagnostic](PHASE7_GPT2_SPLICE.md).

Recompute the paired summary and seeded reload check with:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.verify_gpt2_asymmetric \
  evidence/p7-gpt2-asymmetric evidence/p7-gpt2-budget --reload \
  runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
  runs/gpt2-asymmetric/1701-early4.pt
```

The reload audit rebuilds training, validation and original test windows from the pinned corpus, checks their token hashes, verifies the teacher's frozen endpoint weights in both checkpoints, and reproduces original test Top-1 IDs. Each of five alternate sets has 24 windows, excluding exact duplicates of any original test window or other alternate window. This is not a second set of training seeds. Resource timing is not repeated because only the trained weights and teacher-span assignments differ.

## Five-seed fidelity

| Teacher span allocation | Top-1 agreement | NLL (nats/token) | Teacher KL (nats/token) | Mean same greedy prefix |
|---|---:|---:|---:|---:|
| 5 early, 5 late | 23.80% | 7.465 | 2.356 | 0.64 |
| 4 early, 6 late | 24.79% | 7.409 | 2.351 | 0.72 |

Agreement improved for all five matched seeds, by a mean of 0.99 pp (descriptive paired 95% interval +0.29 to +1.69). The paired NLL and KL intervals crossed zero. Greedy prefix length reached at most two tokens in either arm, and its paired change interval crossed zero. All 200 measured cache/full Top-1 comparisons matched internally in both configurations. The new allocation has exactly the same 67,736,832 parameters, six calls and per-stage cache format. It modestly improved this teacher-forced decision metric under the fixed budget. It did not preserve free generation.

[Per-seed outputs and paired statistics](../evidence/p7-gpt2-asymmetric).

## Reload and alternate holdouts

Both saved seed-1701 models reproduced their original held-out Top-1 IDs after reload. The input hashes and teacher endpoint weights matched. On the five exact-disjoint alternate evaluation groups, agreement rose from 20.21% to 22.66%, with a paired +2.45 pp difference (descriptive interval +0.84 to +4.06). NLL decreased from 7.479 to 7.397. Teacher KL was nearly unchanged. Normalized final hidden-state MSE increased from 0.174 to 0.266 despite the favorable agreement change, reinforcing that coordinate error and next-token decisions should be tracked separately. These five alternate groups characterize one checkpoint pair and are not five independent fits.

[Alternate input groups and reloaded weight hashes](../evidence/p7-gpt2-asymmetric).
