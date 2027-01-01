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
