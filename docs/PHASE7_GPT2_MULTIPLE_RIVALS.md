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

## Results

All five CPU trials completed. The audit found no exact test-window overlap within this study or against the six antecedent studies. No within-trial train, validation or test window overlapped. Each fitted arm used 393,216 adapter parameters during training and the same six-call shared topology after folding.

| Condition | Teacher Top-1 | Corpus token accuracy | Teacher KL (nats/token) | Validation projection ratio |
|---|---:|---:|---:|---:|
| Output only | 26.25% | 8.07% | 2.07076 | 0.87443 |
| One rival | 26.20% | 7.97% | 2.07496 | 0.87182 |
| Four rivals | 25.99% | 7.92% | 2.07334 | 0.87235 |

The four-minus-one Top-1 contrast was −0.21 pp [−0.91, +0.49] with a paired 95% t interval. Four rivals versus output-only was −0.26 pp [−0.82, +0.30]. The mean validation projection ratio for four rivals minus output-only was −0.00208 [−0.00679, +0.00263]. For the three additional competitors only, the contrast was −0.00191 [−0.00647, +0.00264]. The output-only objective therefore already reduces these projected errors substantially. The tested auxiliary objectives did not establish an incremental validation reduction or teacher decision gain. Teacher corpus token accuracy was 21.51%. Both the teacher agreement and accuracy preservation gates remain unmet.

Teacher Top-100 recall averaged 80.68% in all arms. WikiText greedy prefix averaged 0.300, 0.292 and 0.267 tokens, respectively. Mean hand-written prompt prefix was 0.68 tokens in every arm. Cached and uncached decisions matched at all 144 WikiText and 30 hand-written prompt positions per seed and condition. Maximum cache-to-full logit discrepancy was 0.000252.

Execution used Linux CPU on AMD EPYC 9V74, Python 3.12.14, PyTorch 2.16.0+cpu, Transformers 4.57.6, float32 and eager attention. Each process used one PyTorch, OMP and MKL thread. Five seeds ran concurrently under a four-CPU quota. CUDA and cpufreq readings were unavailable. Offline gradient calibration averaged 44.6 seconds for training and 9.0 seconds for validation per split. Mean fit times including monitoring were 103.3, 125.2 and 116.5 seconds under contention. No deployment latency or memory comparison was rerun.

This study tests fixed-anchor competitors under one training budget. Fixed directions can become stale and the rank-16 update subspace can constrain otherwise useful corrections. Given the small effects across these supervision ablations, the next comparison should use the same output objective and shared six-call topology while contrasting rank-16 adaptation with updating the full tied middle blocks. This probes a training-capacity explanation without adding deployed parameters or calls. Equal update counts would control the schedule, while the full-weight optimizer may have higher offline cost.

[Raw trials, paired summaries and figures](../evidence/p7-gpt2-multiple-rivals).

![Projection error by rival group during training and validation](../evidence/p7-gpt2-multiple-rivals/projection-learning.png)
