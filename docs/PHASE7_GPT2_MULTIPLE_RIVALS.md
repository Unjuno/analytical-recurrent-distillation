# GPT-2 multiple-rival margin supervision

The [directional coverage study](PHASE7_GPT2_DIRECTIONAL_COVERAGE.md) found lower projected errors on validation after training but uncertain teacher decision gains. A single fixed rival per position may cover too little of the competition in a large vocabulary. A competing explanation is that the common output distillation objective already accounts for the observed reduction or that the fixed-anchor directions go stale during training.

Use seeds 4101–4105 with the same frozen six-call anchor, tied rank-16 adapters, 48 train, 12 validation and 24 test windows per seed, equal initialization, batch size two, and 24 AdamW updates. The three arms share an all-token output distillation loss. The output-only control adds no state objective. The one-rival arm supervises the projected residual for the strongest non-teacher token in the frozen student's output at positions 4, 8, 12 and 16. The four-rival arm adds the three next strongest non-teacher tokens at every one of those positions, equally averaging the sixteen squared projections. Each auxiliary projection loss is calibrated to the same mean initial normalized state MSE on training data and multiplied by 0.25. One and four refer to rivals per decision. The positions and the underlying deployment graph are fixed.

The gradient for each pair is taken through the frozen suffix of the starting student. The readout is linear, so the paired margin before differentiation is the inner product of the post-normalization hidden state with the difference of the two selected vocabulary rows. This exactly represents the margin over real numbers. The implementation checks numerical equivalence to subtraction of gathered full logits and verifies that no state after a decision position receives gradient. It holds the directions fixed across updates. Their span need not attain rank sixteen if some are dependent. Target selection and scaling for training use training windows only. Validation gradients are computed for monitoring and never enter the optimizer.

Record projection curves at updates 0, 12 and 24 for the first rival and the three additional rivals, with errors normalized by the respective frozen anchor mean. This determines whether adding supervision decreases projected error beyond the output loss alone. The primary comparison is four-rival versus one-rival teacher Top-1 over all held-out token positions at step 24. A positive lower endpoint of the paired seed-level 95% t interval supports improvement. Both comparisons with output-only, actual token accuracy, last-token agreement, Top-100 recall, KL, state error, greedy prefixes and cache agreement are secondary. Evaluate the folded student alone. Retain raw results including any repeated windows and count each repeated exact test window only once in the primary aggregate. The study does not repeat timed deployment benchmarks.

```bash
for seed in 4101 4102 4103 4104 4105; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_global_trajectory \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
    runs/gpt2-multiple-rivals-new "$seed" --fixed-step --multiple-rivals
done
python -m ard6.verify_gpt2_global_trajectory \
  runs/gpt2-multiple-rivals-new evidence/p7-gpt2-directional-coverage \
  --additional-previous evidence/p7-gpt2-directional-distill \
  --additional-previous evidence/p7-gpt2-global-trajectory \
  --additional-previous evidence/p7-gpt2-checkpoint-control \
  --additional-previous evidence/p7-gpt2-latest-boundary \
  --additional-previous evidence/p7-gpt2-suffix-sensitivity \
  --fixed-step --multiple-rivals
```
