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

## Results

| Selector | Teacher Top-1 | Teacher in Top-100 |
| --- | ---: | ---: |
| Frozen | 20.99% | 79.43% |
| Fixed correction on all positions | 25.52% | 80.47% |
| Uniform exact-budget random expectation | 22.42% | 79.72% |
| Lowest baseline margin | 22.50% | 79.90% |
| Highest baseline margin | 22.03% | 79.22% |
| Learned hidden-state mask | 22.55% | 79.58% |
| Teacher-aware ceiling at matched budget | 28.65% | — |

Matched budgets ranged from 25–262 of 384 decisions. Across five splits, the learned mask changed teacher Top-1 by +0.13 pp relative to the uniform random expectation (descriptive paired 95% t interval −1.08 to +1.35 pp) and +0.05 pp relative to the lowest-margin selector (−1.14 to +1.25 pp). The random distribution, conditional on the five test sets and independent uniform draws, expected 27.41 net additional decisions with a central 95% range of 16–39. The learned mask added 30. The exact conditional probability that random matches or exceeds this gain is 0.360. This describes the observed sets and does not estimate an effect across a wider population.

Low-margin selection captured 65 rescued decisions and also made 36 formerly correct decisions incorrect. Learned selection captured 50 rescues and broke 20 correct decisions, with nearly equal net agreement. The learned selector did not establish better routing than matched-rate random or low-margin selection. Even the teacher-aware ceiling only achieved 28.65% at these budgets, so this fixed choice of baseline versus existing residual readout cannot reach the 99% target. That ceiling is specific to these decisions and correction. No generation or resource measurement was repeated.

[Replayed margins, paired results and exact random distributions](../evidence/p7-gpt2-matched-routing).
