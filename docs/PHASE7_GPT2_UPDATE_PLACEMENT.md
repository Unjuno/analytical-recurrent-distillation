# Matched trainable budgets for GPT-2 update placement

Retain the same six-call anchored GPT-2 checkpoint and keep each pair of middle blocks shared. Compare a rank-256 update to the final hidden state with rank-16 updates on the query/key/value, attention output, and two FFN projections in each of the two shared middle pairs. The readout correction has 2×768×256 = 393,216 training parameters. The middle projections contribute 2×16×(3,072+1,536+3,840+3,840) = 393,216 training parameters, counted once per parameter object. The readout factors are multiplied into one 768×768 residual matrix at evaluation. The middle factors are folded into the existing matrices and introduce no new deployed parameters. Check that the two applications of each middle block still share all parameter objects after folding. Both variants use one vocabulary projection and retain all six calls and separate KV slots. The readout implementation adds 589,824 matrix weights and 589,824 nominal MACs per token after combining its factors. The folded middle update adds no matrix MACs relative to the six-call baseline.

Both fits start with zero effective correction. The low-rank readout begins at the original frozen output. The comparison tests update placement at equal trainable capacity under this initialization. The same seeds and batch indices are used, although factor dimensions and initial scales differ. Use 12 AdamW updates at learning rate 0.001 without decay, with 2 windows per update. Optimize soft teacher-distribution cross-entropy plus 0.25 times the [teacher-winner hinge](PHASE7_GPT2_RANKED_READOUT.md). Select validation checkpoints at steps 0, 3, 6, 9 and 12 subject to KL no worse than the frozen validation score, then maximize Top-1, breaking ties by lower KL and earlier step. The update counts match. Training FLOPs differ because the middle update differentiates through repeated transformer calls.

Use seeds 3001–3005, with 64 training, 12 validation and 24 test windows from their respective official WikiText-2 partitions. Test teacher-forced Top-1, Top-100, corpus accuracy and NLL, teacher KL, and free greedy prefixes on 24 corpus and five fixed hand-written prompts. Verify the readout hook and exact shared parameter identity, numerical folding equivalence and cached/full decisions. The primary hypothesis is that corrections inside the recurrent computation recover teacher decisions better than an equally sized readout-only update. Tying the middle update across uses could limit expressivity or make fitting harder. This is a single checkpoint and short update budget. Latency and peak memory are not measured here.

```bash
for seed in 3001 3002 3003 3004 3005; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_update_placement \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
    runs/gpt2-update-placement-new "$seed"
done
python -m ard6.verify_gpt2_update_placement \
  runs/gpt2-update-placement-new evidence/p7-gpt2-ranked-readout
```

## Results

| Correction | Teacher Top-1 | Teacher in Top-100 | Corpus accuracy | NLL | Teacher KL | WikiText prefix | Hand-written prefix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 21.25% | 75.99% | 4.95% | 7.599 | 2.417 | 0.325 | 1.00 |
| Readout | 24.32% | 77.97% | 5.52% | 7.442 | 2.316 | 0.342 | 0.80 |
| Shared middle | 23.75% | 80.47% | 6.25% | 7.332 | 2.234 | 0.367 | 0.52 |

Relative to readout, the middle updates gained 2.50 pp in teacher Top-100 inclusion (descriptive paired 95% t interval +0.36 to +4.64 pp) and lowered next-token NLL by 0.111 nats/token (−0.185 to −0.037), both in every split. Teacher Top-1 changed by −0.57 pp (−3.09 to +1.95 pp) and teacher KL by −0.082 (−0.179 to +0.014). Top-1 exceeded the frozen baseline in every split in both arms and remained below the 99% target. These results suggest a benefit from middle placement for candidate coverage at this budget, with no established Top-1 benefit over readout placement. The arms differ in factor rank, initial scale, and where gradients propagate. This comparison does not isolate placement from those factors.

Free-generation mean prefix changed by +0.025 tokens relative to readout on WikiText (−0.100 to +0.150). On the five fixed hand-written prompts the change was −0.28 (−0.56 to +0.003). That interval reflects variation across fits on the same prompts. All 870 cached/full Top-1 choices agreed within each arm, and the largest absolute logit discrepancy was 3.51e−4. Exact student parameter sharing was verified after folding. There was no exact test-window overlap within this study or with the preceding ranked-readout study. Fits took 14.8–41.0 seconds for readout and 37.6–44.1 seconds for the middle updates under concurrent CPU load, excluding dataset preparation and teacher scoring. [Raw trials, validation histories and paired summaries](../evidence/p7-gpt2-update-placement).
