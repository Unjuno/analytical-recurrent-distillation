# GPT-2 latest-boundary supervision

The [checkpoint-controlled study](PHASE7_GPT2_CHECKPOINT_CONTROL.md) reduced mean aligned state error with a four-boundary auxiliary loss. Its held-out Top-1 interval spanned zero. The next hypothesis is that concentrating the same auxiliary coefficient on the last supervised state improves teacher decisions. An alternative is that equal supervision regularizes the shared recurrence, or that lower state MSE at any one boundary need not preserve the downstream logit ordering.

Use seeds 3701–3705, 48 training windows, 12 validation windows and 24 test windows per seed. Compare output-only training, four equally weighted normalized errors, and the latest error alone at student call 5 mapped to teacher call 11. The auxiliary coefficient is 0.25 for both supervised arms. The scaling denominator for each error is the mean squared teacher activation from the training split. The two tied middle pairs, starting checkpoint, adapter rank 16, initialization, data order and AdamW budget of 24 updates are held constant. Comparisons share data and randomization within seed.

The primary contrast is terminal teacher Top-1 for latest-only minus four-boundary supervision. Require a positive paired 95% t interval to count improvement as supported by this sample. Treat the comparison with output-only, validation-selected checkpoints, boundary NMSE, distribution divergence and greedy prefix as secondary. Five splits give limited precision. The comparison also increases the coefficient on call 5 from 0.0625 to 0.25, so it tests allocation of a fixed auxiliary coefficient. The deployment graph is unchanged. This test measures fit time and fidelity. It does not repeat inference resource measurements.

Use the local teacher, tokenizer, text corpus and student checkpoint from the previous study. Execute in a new directory.

```bash
for seed in 3701 3702 3703 3704 3705; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_global_trajectory \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
    runs/gpt2-latest-boundary-new "$seed" --fixed-step --latest-boundary
done
python -m ard6.verify_gpt2_global_trajectory \
  runs/gpt2-latest-boundary-new evidence/p7-gpt2-checkpoint-control \
  --additional-previous evidence/p7-gpt2-global-trajectory \
  --fixed-step --latest-boundary
```
