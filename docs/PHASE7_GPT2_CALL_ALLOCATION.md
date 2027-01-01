# GPT-2 asymmetric recurrent call allocation

Keep two frozen endpoints, two unique trainable middle blocks, and six total calls. Compare the previous 2+2 middle schedule with 3+1. Both schedules initialize the early and late blocks with identical averages of teacher blocks 1–5 and 6–10 respectively (zero-based), before per-group training. The asymmetric schedule matches teacher state boundaries (1, 3, 4, 6, 11), against (1, 4, 6, 9, 11) for 2+2. Both use two groups of 24 local updates on the same windows, followed by 48 global updates with the same hard/soft mixture. The number of residual targets per local group changes, and the loss averages within each group. Each invocation retains a separate cache slot despite shared weights. No additional projection or activation is added.

The hypothesis is that the early compression span benefits more from a third application than the late span does from a second. The late single call may instead become the limiting approximation and work against gains upstream. Report matched original test windows and fixed prompts on five seeds. Reload the prespecified seed-1701 checkpoint and confirm its original predictions and teacher endpoints. Compare to the 2+2 checkpoint on the same alternate held-out windows used by the prior allocation study. This reload is one training seed. No new latency claim is made because the graph's calls, parameter count and cache occupancy are unchanged, although weight reuse scheduling could affect real timings.

```bash
for seed in 1701 1702 1703 1704 1705; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_choice \
    runs/gpt2-source runs/wikitext2 runs/gpt2-call-allocation-new "$seed" \
    --calls 6 --anchored --steps 48 --early-three
done
```

For the reload experiment, add `--weights runs/gpt2-call-allocation/1701-3-1.pt` when regenerating seed 1701. [Source and dataset hashes](PHASE7_GPT2_DISTILL.md), [2+2 trained control](PHASE7_GPT2_BUDGET.md) and [motivation from block restoration](PHASE7_GPT2_SPLICE.md).

Reproduce the paired and reload analysis with:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.verify_gpt2_asymmetric \
  evidence/p7-gpt2-call-allocation evidence/p7-gpt2-budget --call-allocation --reload \
  runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
  runs/gpt2-call-allocation/1701-3-1.pt
```

The adapter refactor was checked on a small random GPT-2 model by comparing parameters against the prior 2+2 code after two local and two global steps with matching seeds. The 3+1 smoke check also verified three aliases of the early weight tensor, a distinct late tensor, numerical cache/full consistency and cache occupancy corresponding to six calls.

## Results

| Middle calls | Teacher Top-1 | Teacher KL (nats/token) | NLL (nats/token) | Mean matching greedy prefix |
|---|---:|---:|---:|---:|
| 2 early, 2 late | 23.80% | 2.356 | 7.465 | 0.64 |
| 3 early, 1 late | 24.32% | 2.245 | 7.349 | 0.64 |

The mean paired agreement change was +0.52 pp (descriptive 95% interval −0.55 to +1.59). Paired KL and NLL differences were −0.111 and −0.116 nats/token, and both intervals crossed zero. Free generation did not improve on average. All 200 cache/full internal Top-1 comparisons matched for each arm. Both students have 67,736,832 deployed parameters, six calls, and the same KV tensor shapes. These measurements do not establish that allocating an additional early call improves fidelity at fixed total depth. The earlier teacher restoration result demonstrated sensitivity to the whole early span, while this run changes the approximation of both spans under a fixed budget.

[Paired seed records and intervals](../evidence/p7-gpt2-call-allocation).

## Reload check

Both reloaded seed-1701 students reproduced their recorded original test Top-1 IDs and exactly preserved the frozen endpoints. In the alternate evaluation windows agreement averaged 20.21% for 2+2 and 21.88% for 3+1, a paired +1.67 pp (descriptive interval −0.37 to +3.71). Relative final-state MSE increased from 0.174 to 0.214. This secondary result varies input sets for one trained checkpoint pair and is not another replication over training seeds. No inference timing was repeated for the two schedules.

[Alternate-window results and checkpoint identities](../evidence/p7-gpt2-call-allocation).
