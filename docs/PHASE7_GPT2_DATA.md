# GPT-2 training window budget

Compare 32 and 128 training windows per seed at the same update budget on the anchored six-call model. Use the same five WikiText-2 seeds, two local pairs with 24 updates each, 48 global updates, hard/soft objective and validation-temperature KL selection. The first 32 windows of the larger pool are the same as the previous smaller pool. Validation and test windows stay fixed. Sampling is with replacement during updates, so the larger pool changes which windows are visited and how frequently, while holding the number of tokens per update fixed. Offline target preparation requires more teacher computation and storage. The unchanged graph does not imply quality equivalence.

Compare the paired teacher agreement, NLL, KL and matching greedy prefix. Verify test/validation identity and nested training pools from token hashes. As an additional evaluation, reload the two actual seed-1701 checkpoints and score both on five independently sampled sets from the official test partition. Exclude the original five sets' exact window tuples and record the overlap audit. The added sets assess sensitivity to held-out windows for one training seed only. No timing is rerun because architecture, dtype and cache shapes are unchanged.

```bash
for seed in 1701 1702 1703 1704 1705; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_choice \
    runs/gpt2-source runs/wikitext2 runs/gpt2-data-new "$seed" \
    --calls 6 --anchored --steps 48 --train-windows 128
done
```

Add `--weights runs/gpt2-data-budget/1701-anchor6-128.pt` when regenerating seed 1701 for the reload check. The comparison checkpoint is the saved seed-1701 48-update weight from [the fixed-data experiment](PHASE7_GPT2_BUDGET.md). [Pinned model and WikiText-2 checksums](PHASE7_GPT2_DISTILL.md).

Recompute the summaries and additional holdouts with:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.verify_gpt2_data \
  evidence/p7-gpt2-data-budget evidence/p7-gpt2-budget --reload \
  runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
  runs/gpt2-data-budget/1701-anchor6-128.pt
python -m ard6.plot_gpt2_data evidence/p7-gpt2-data-budget
```

The reload check also verifies the original test predictions from both stored checkpoints. Additional sets are disjoint by exact token sequence from each other and from all original test windows, with 24 windows per set. This does not guarantee independence of natural-language content across windows. Timing fields in the training records are concurrent wall times for global updates and do not include offline preparation.

## Paired results on the original holdouts

| Training pool | Teacher Top-1 | NLL (nats/token) | Teacher KL (nats/token) | Mean greedy prefix |
|---|---:|---:|---:|---:|
| 32 windows | 23.80% | 7.47 | 2.36 | 0.64 |
| 128 windows | 23.49% | 7.45 | 2.40 | 0.64 |

The paired Top-1 change was −0.31 pp, with a descriptive 95% interval −2.13 to +1.51 pp. NLL changed by −0.015 nats/token and KL by +0.048, with both paired intervals crossing zero. Internally cached and uncached Top-1 agreed for all 200 generated positions for each budget. This fixed-update experiment did not show a clear gain from a larger pool. More distinct windows can be sampled, while individual windows are visited less often. A comparison that scales the number of updates along with the pool size would answer a different question.

## Additional exact-disjoint test windows

Both seed-1701 checkpoints reproduced their saved original test Top-1 predictions. Token hashes verified the shared 32-window prefix and unchanged validation/test inputs for all five runs. The sampled train, validation and test sets had no exact 17-token duplicates between partitions within a seed. The additional 120 test windows were exact-disjoint from the original test windows and each other.

On the additional windows for seed 1701, the 128-window training model agreed with the teacher on 23.07% of positions versus 20.26% for the 32-window model. The mean change was +2.81 pp, with agreement improvements in all five new window groups. NLL fell from 7.50 to 7.40 and KL from 2.41 to 2.34. These groups sample evaluation inputs for the same two fitted checkpoints. Their variation does not estimate training-seed variation. The additional finding therefore shows a benefit for one training seed without overturning the lack of a consistent five-seed gain.

![Training pool effects on original and additional holdouts](../evidence/p7-gpt2-data-budget/data-budget.png)

[Raw results, checkpoint hashes and tables](../evidence/p7-gpt2-data-budget).
