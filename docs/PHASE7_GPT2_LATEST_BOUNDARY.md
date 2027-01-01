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

## Error check

Let (h_s,h_tinmathbb{R}^{768}) be the paired hidden states of one token at student call 5 and teacher call 11. Let (f_s,f_t:mathbb{R}^{768}ightarrowmathbb{R}^{50257}) denote the remaining final-block and readout maps for that token with their respective earlier-token states held fixed. If the student suffix obeys a local Lipschitz bound (L) in the region between these two input states, then
[
|f_s(h_s)-f_t(h_t)|_infty
le L|h_s-h_t|_2+|f_s(h_t)-f_t(h_t)|_infty.
]
The second term includes map differences and the differing context held fixed for each suffix. If the left side is strictly below half of the teacher's logit margin, the teacher argmax is preserved. This is a sufficient per-token condition. The study measures a mean normalized state error and does not estimate either term as a per-token bound. The experiment separately audits decision agreement rather than using reduced MSE to infer it. Greedy continuation is also evaluated separately because divergent history can change both suffix maps.

## Execution environment

Linux CPU on AMD EPYC 9V74, Python 3.12.14, PyTorch 2.16.0+cpu and Transformers 4.57.6. Eager attention and float32 were used. Each process used one PyTorch intra-op thread and set OMP and MKL to one thread. Five seeds ran concurrently within a four-CPU cgroup quota, so fit time includes contention. The guest did not expose CPU frequency through cpufreq. CUDA was unavailable. No timed inference warmup or measurement loop was used in this ablation.

## Results

All five trials completed. Exact test windows were disjoint across the five seeds and from the preceding two trajectory studies. Within each trial the window-identity audit found no train, validation or test overlap. The table reports held-out means at the predetermined 24th update. The frozen checkpoint averaged 22.14% teacher Top-1 on these same windows.

| Objective | Teacher Top-1 | Corpus token accuracy | Teacher KL (nats/token) | Call-5 NMSE |
|---|---:|---:|---:|---:|
| Output only | 26.46% | 8.65% | 2.07032 | 0.17610 |
| Four boundaries | 26.61% | 8.70% | 2.06987 | 0.17409 |
| Latest boundary | 26.51% | 8.75% | 2.07133 | 0.17431 |

The primary Top-1 difference, latest minus four boundaries, was −0.10 percentage points with a paired 95% t interval of [−0.28, +0.07]. Latest minus output-only was +0.05 pp [−0.22, +0.32]. Latest-only reduced call-5 NMSE by 0.00178 relative to output-only, with a signed difference interval of [−0.00264, −0.00092]. The difference relative to four boundaries was +0.00022 [−0.00057, +0.00101]. All three objectives selected the same updates (0, 24, 15, 21, 21) on validation. The selected-checkpoint mean Top-1 rates were 26.67%, 26.56% and 26.72%, respectively.

Mean teacher-matched greedy prefixes at step 24 were 0.383 WikiText tokens and 0.56 hand-written prompt tokens for each objective. Cached and uncached decoding agreed on all 144 WikiText and 30 hand-written prompt positions per seed and condition. Maximum absolute cache-to-full logit difference across evaluated cases was 0.000145.

Concentrating the auxiliary coefficient on the last supervised state did not improve final decisions under this budget. The four-boundary objective matched or exceeded its average state fit at the latest boundary. One competing explanation is that the earlier terms improve the input to the final shared pair. Another is that the state metric assigns equal importance to directions with very different effects on teacher decision margins. The next diagnostic can compare actual margin errors against state errors projected through the student suffix on held-out tokens. Training a weighted state loss would require a separate train-only calibration and a fresh test split.

[Raw trials, paired statistics and figure](../evidence/p7-gpt2-latest-boundary).

![Boundary errors and paired teacher Top-1](../evidence/p7-gpt2-latest-boundary/trajectory.png)
