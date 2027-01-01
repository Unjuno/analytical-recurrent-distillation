# Matched-budget routing controls for GPT-2

Compare the previously fitted [hidden-state router](PHASE7_GPT2_HIDDEN_ROUTING.md) to a uniform random subset and to the lowest and highest frozen-student margins at identical correction counts. Use the exact same 384 teacher-forced test decisions per split and the same cached baseline and fixed readout outputs. Reconstruct the six-call frozen model from configuration and checkpoint without loading teacher weights. Replay its logits to recover the Top-1 minus Top-2 margin and verify exact equality of the baseline token IDs. Margin ties are ordered by position.

For a split with n decisions, let gᵢ be the change in correctness against the teacher when choosing fixed correction for decision i, so gᵢ is −1, 0 or +1. The learned router selected k decisions. For each control, choose exactly k positions. The net count change is the sum of gᵢ over selected positions. Uniform exact-k routing has expected gain k·sum(gᵢ)/n. If a, b and c are counts of +1, −1 and zero, the probability of selecting u rescues and v harmful corrections is C(a,u)·C(b,v)·C(c,k−u−v)/C(n,k). Sum over u−v to get the exact discrete random-gain distribution. An offline Oracle ceiling chooses the k largest gᵢ. No teacher is consulted when ranking the margin controls.

Exact budget matching uses the learned mask's test count and the whole test split to order margins. The margin controls are therefore offline comparators. This experiment assesses routing decisions on fixed histories, not autoregressive generation, cache consistency, inference latency or deployment performance. The five paired intervals describe variation across window sets and learned masks around one checkpoint. Exact random envelopes describe subset sampling conditional on each particular test split.

```bash
for seed in 2601 2602 2603 2604 2605; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_matched_routing \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
    evidence/p7-gpt2-hidden-routing runs/gpt2-matched-routing-new "$seed"
done
python -m ard6.verify_gpt2_matched_routing \
  runs/gpt2-matched-routing-new evidence/p7-gpt2-hidden-routing
```
