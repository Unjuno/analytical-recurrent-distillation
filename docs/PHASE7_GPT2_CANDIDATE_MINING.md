# Mining windows with missing teacher candidates

Train the same shared rank-16 middle updates on a frozen six-call GPT-2 checkpoint. Use fresh WikiText-2 seeds 3301–3305 with 128 official training windows, 12 validation and 24 test. Both arms see the same first 24 windows in the same order over 12 updates. At the fork, score each of the remaining 104 training windows by how many of its 16 teacher winners fall outside the current student’s top 100. The primary mined arm uses the 24 windows with the most misses. A seeded permutation breaks ties. The uniform comparator uses the first 24 windows of the same seed-specific random order. Both arms apply the same permutation of the chosen set before training, with two windows per update. This retains identical optimizer exposure, and either arm uses 48 distinct source windows over the full run. No evaluation windows enter mining or training.

Keep the same AdamW learning rate 0.001, teacher distribution and winner-hinge loss, and validation selection as the [exposure study](PHASE7_GPT2_MIDDLE_EXPOSURE.md). Validation selects a checkpoint from steps 0 through 24 every three steps, with a KL guard followed by teacher Top-1, lower KL and earlier step. The mining stage requires offline teacher and student scoring on all 104 candidate windows. Selected labels are recomputed for training. The uniform arm labels only its selected windows. Record extra offline scoring cost and the miss count shift in the selected windows. The inference graph, weight count and cache slots stay at the six-call configuration after folding.

The hypothesis is that exposing more missing-candidate decisions can raise held-out Top-100 and teacher Top-1. The alternative is that extreme low-recall windows provide a biased training distribution and worsen generalization. The key comparisons are paired teacher Top-1 and Top-100 on the 24 held-out windows per seed. Also report actual corpus accuracy, NLL, KL, and greedy prefix on the corpus and five fixed hand-written prompts. Teacher is used for offline mining, labels and evaluation. Inference latency and peak memory are not remeasured.

```bash
for seed in 3301 3302 3303 3304 3305; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_candidate_mining \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
    runs/gpt2-candidate-mining-new "$seed"
done
python -m ard6.verify_gpt2_candidate_mining \
  runs/gpt2-candidate-mining-new evidence/p7-gpt2-fork-rollout
```

## Results

| Schedule | Teacher Top-1 | Teacher in Top-100 | Teacher KL | WikiText greedy prefix | Hand-written greedy prefix |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | 22.19% | 76.67% | 2.414 | 0.350 | 1.00 |
| Uniform second half | 24.69% | 79.48% | 2.233 | 0.333 | 0.84 |
| Mined second half | 24.74% | 80.31% | 2.248 | 0.292 | 0.88 |

Mining raised the average number of missing teacher candidates in the selected training windows from 3.41 to 5.78 per 16 positions. The two schedules shared a mean 7.2 of their 24 second-half windows. On held-out data, the paired mined-minus-uniform Top-1 change was +0.05 pp (descriptive paired 95% interval −2.35 to +2.45 pp), and the Top-100 change was +0.83 pp (−0.85 to +2.52 pp). KL changed by +0.015 nats per token (−0.006 to +0.036). The strongest observed shift was in training-window difficulty. The data do not establish a test fidelity gain. In two of five splits both validation rules selected a checkpoint before the intervention, yielding the same test model in those splits.

Mean WikiText greedy prefix changed by −0.042 tokens (−0.115 to +0.031), and hand-written prefix by +0.04 (−0.23 to +0.31). Neither schedule demonstrated improved generation over the frozen baseline on the fixed hand-written prompts. Teacher Top-1 remains far below the 99% target. All 870 cached/full choices matched within each arm, and maximum absolute cache/full discrepancy was 2.29e−4. No exact test window overlapped another split or the preceding rollout study's test data.

Mining and labeling at the fork took 92.0–108.8 seconds per seed under concurrent one-thread CPU load. Full fit times including the fork operation averaged 180.0 seconds for mining and 78.8 seconds for uniform selection. The extra teacher and student candidate scoring is part of offline cost. No inference timing or memory claim follows from these fits.

![Paired Top-1 and candidate coverage by training selection](../evidence/p7-gpt2-candidate-mining/paired-mining.png)

[Raw candidate scores, schedules, checkpoint selections and paired summaries](../evidence/p7-gpt2-candidate-mining).
