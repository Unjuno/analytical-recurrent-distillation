# Token-local margin routing for GPT-2 residual readout

Start from the frozen six-call student and fit the final-state affine residual readout in [the previous experiment](PHASE7_GPT2_RESIDUAL_READOUT.md). For a particular token, compute the two largest baseline logits and their difference m. Use the baseline logits when m is at least threshold τ. Otherwise add the full learned residual logit correction. Equality keeps the baseline. The two boundary arms are always baseline and always corrected. The router uses only the student's baseline logits at inference and does not change the six block calls.

The hook computes the existing vocabulary projection for all tokens, gathers selected states, applies the 590,592-parameter affine correction and projects it through the same vocabulary weights. This implementation adds a top-2 operation and a second vocabulary projection for routed tokens, unlike the previous fixed hidden-space correction, which used one vocabulary projection after the residual sum. The fixed arm here uses the same separate delta projection for a matched numerical comparison. Route fractions quantify work selection. They do not establish a latency benefit over the more efficient existing fixed implementation. No new latency or peak-memory measurements are made.

With width d and vocabulary V, the separate delta head nominally adds d² + dV dense MACs per routed token. A single-projection fixed residual adds only d² MACs relative to the frozen student. Even ignoring top-2, gathers and memory writes, the routed fraction must be below d/(d+V), about 1.5% for d=768 and V=50,257, to beat the fixed implementation in those MACs. Threshold calibration here optimizes quality with a candidate-coverage constraint. This experiment does not optimize compute or claim a cheaper head.

Select the ridge penalty on official validation hidden MSE. Search thresholds 0, 0.25, 0.5, 1, 2, 4 and always-on. Retain thresholds that preserve validation Top-100 coverage, then maximize Top-1 matches, breaking ties by lower KL, fewer routed positions and listed order. Thresholds are calibrated once offline. Use the same windows for both controls and routed arms: five seeds 2501–2505 with 64 training windows, 12 validation windows and 24 test windows, each with 16 next-token targets. Test free generation on the first eight tokens of those 24 test windows and the five previously used hand-written prompts. The teacher supplies offline targets and continuations.

The hypothesis is that protecting high-margin choices can retain part of the fixed correction's Top-1 benefit while preserving more of the frozen model's free-generation behavior. The alternative is that the student's confidence is poorly aligned with its mistakes, making either always-on or always-off preferable. Report corpus agreement, accuracy, Top-100, KL/NLL, matching greedy prefix, first-token agreement, route fraction and cache consistency. The five paired intervals describe data and fit variation around one checkpoint.

```bash
for seed in 2501 2502 2503 2504 2505; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_margin_routing \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
    runs/gpt2-margin-routing-new "$seed"
done
python -m ard6.verify_gpt2_margin_routing \
  runs/gpt2-margin-routing-new evidence/p7-gpt2-generation-gate
```

## Results

| Readout | Teacher Top-1 | Teacher Top-100 | WikiText mean greedy prefix | Hand-written mean greedy prefix | Routed corpus tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | 22.19% | 79.01% | 0.167 | 1.00 | 0% |
| Fixed correction | 26.93% | 81.72% | 0.258 | 0.44 | 100% |
| Margin routed | 26.93% | 81.51% | 0.258 | 0.48 | 86.67% |

Validation selected thresholds 0.5, 1, 2, 4 and 4, in seed order. Test routing ranged from 51.04% to 100%, and the last two fits routed every corpus position. Relative to fixed correction, the paired Top-1 change was 0.00 pp (descriptive paired 95% t interval −0.23 to +0.23 pp), with Top-100 change −0.21 pp (−1.19 to +0.77 pp). Across 1,920 decisions the router protected two choices broken by fixed correction and missed two choices rescued by it. Teacher KL was 2.064 routed versus 2.019 fixed and 2.379 frozen. NLL was 7.154 versus 7.100 and 7.488. The gate did not establish a quality gain over the fixed correction, and 99% agreement remains unmet.

The paired mean hand-written prefix change relative to fixed correction was +0.04 tokens (−0.07 to +0.15), and relative to frozen it was −0.52 (−0.66 to −0.38). WikiText prefix was unchanged relative to fixed correction on every split. The router selected 84.03% of the cached WikiText queries and 76.00% of hand-written queries. The 86.67% corpus selection rate is far above the nominal MAC break-even against the one-projection fixed version. Matching quality with fewer delta projections in the separated implementation does not establish a deployment saving.

All 870 cached/full choices agreed internally in each arm, with maximum absolute discrepancy 2.37e−4. Cache occupancy was identical by prompt. No exact test window overlapped another split in this study or the gain-selection study. The fits share one checkpoint, and hand-written results reuse five prompts. [Raw trials, masks, validation traces and paired summaries](../evidence/p7-gpt2-margin-routing).
