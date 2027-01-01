# Split trainable budget for GPT-2 middle and readout updates

Keep the six-call anchored checkpoint and use rank 8 across the four adapted projections in each of the two shared middle pairs. Use rank 128 for the affine residual at the final hidden state. Each site uses 196,608 training parameters and both together use 393,216. The controls in the [update-placement experiment](PHASE7_GPT2_UPDATE_PLACEMENT.md) used the full 393,216 at one site. All effective updates start at zero. Run the same 12 AdamW updates at learning rate 0.001, no decay, batch size 2 windows and the same minibatch order as the controls. Use the same teacher-distribution cross-entropy plus 0.25× winner hinge. Candidate checkpoints obey the same validation KL guard and are ranked by teacher Top-1, KL and earlier step.

The hypothesis is that partial updates at both sites can combine candidate coverage and teacher-winner ranking improvements. A competing outcome is that halving the rank of each site leaves too little capacity or that the two parameterizations learn redundant directions. Compare on the exact previous five split sets, verified by hashes, and distinguish teacher Top-1 from Top-100, accuracy, NLL and KL. Record greedy prefixes on 24 corpus and five hand-written prompts per split. This is an exploratory comparison on already examined test sets. Any apparent improvement needs confirmation on fresh splits.

Fold the rank-8 adapters into the middle projection weights and preserve parameter identity within each matched pair of recurrent calls. Combine the final factors into a residual matrix. This deployment adds the same dense readout matrix as the single-site readout prototype, while the middle portion adds no weight storage or inference MACs. It retains the separate cache slots and one vocabulary projection. Verify folded and direct logits and cached/full Top-1. This experiment does not repeat the CPU latency or peak-memory benchmark.

```bash
for seed in 3001 3002 3003 3004 3005; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_split_budget \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
    evidence/p7-gpt2-update-placement runs/gpt2-split-budget-new "$seed"
done
python -m ard6.verify_gpt2_update_placement \
  runs/gpt2-split-budget-new evidence/p7-gpt2-update-placement --split
```

## Results

| Allocation | Teacher Top-1 | Teacher in Top-100 | Teacher KL | WikiText greedy prefix | Hand-written greedy prefix |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | 21.25% | 75.99% | 2.417 | 0.325 | 1.00 |
| Readout only | 24.32% | 77.97% | 2.316 | 0.342 | 0.80 |
| Shared middle only | 23.75% | 80.47% | 2.234 | 0.367 | 0.52 |
| Half middle, half readout | 24.58% | 77.76% | 2.279 | 0.350 | 0.76 |

The split fit changed teacher Top-1 by +0.26 pp versus readout (descriptive paired 95% interval −3.69 to +4.21 pp), and +0.83 pp versus middle (−1.62 to +3.29 pp). It lost 2.71 pp of candidate coverage relative to middle (−4.11 to −1.31 pp), with a loss in all five splits. Compared with the frozen baseline, the split arm increased teacher Top-1 by +3.33 pp (+1.69 to +4.97) and lowered teacher KL by 0.138 nats/token (−0.175 to −0.100). The paired results do not establish complementary gains from this particular allocation. They do not rule out a different split or longer training. All arms are well below the 99% fidelity target.

The split arm changed greedy-prefix length by +0.008 on WikiText and −0.04 on the hand-written set relative to readout. Both intervals span zero. All 870 cached/full choices matched within the split arm, and maximum absolute logit discrepancy was 2.37e−4. Parameter sharing and folded logit equivalence were verified. The split fit took 30.7–37.0 seconds in concurrent one-thread CPU jobs, excluding teacher scoring and checkpoint reconstruction. The single-site controls were timed in an earlier session. No latency or peak-memory measurements were made. The input windows and teacher decisions match the previous control files for all five pairs.

![Paired candidate coverage and Top-1 by budget allocation](../evidence/p7-gpt2-split-budget/paired-placement.png)

[Raw trials, provenance hashes and paired summaries](../evidence/p7-gpt2-split-budget).
