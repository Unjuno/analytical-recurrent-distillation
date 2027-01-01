# GPT-2 full tied-middle adaptation

The [multiple-rival experiment](PHASE7_GPT2_MULTIPLE_RIVALS.md) found no incremental held-out decision gain from the tested auxiliary losses. One competing explanation is that rank-16 adapters constrain which corrections can be learned. This comparison expands the set of trainable middle weights while retaining the same shared six-call inference topology. It does not relax parameter tying or update the first or last anchored block, embeddings, final LayerNorm or readout.

Use seeds 4201–4205, 48 training windows, 12 validation windows and 24 test windows per seed, the same starting checkpoint, common minibatches of two and 24 AdamW updates. All fitted arms use teacher soft-target cross entropy and the existing 0.25 winner hinge term. The comparator updates the tied rank-16 factors at learning rate 0.001 and folds them after fitting. The two full-weight arms update every parameter of both tied middle blocks, at 0.00003 and 0.0001. Both rates are fixed in advance. The lower-rate full update is the primary contrast with adapters. The higher-rate arm probes step-size sensitivity and is reported separately. Learning rates differ with parameterization, so the primary contrast tests complete fitting procedures. The larger optimizer state and offline training cost are allowed. Model calls, shared parameter identity, tensor shapes and parameter count must match after fitting.

Evaluate the predeclared terminal step on each arm. Record train and validation teacher agreement and KL, test Top-1, actual token accuracy, Top-100 recall, KL, NLL, aligned state error, greedy prefixes, cache agreement and fit time. Independence checks use the official split and remove any repeated exact windows from the primary test aggregate. Retain all raw trials. An increase in train agreement alone is evidence of greater fit, with uncertain transfer. A paired 95% t interval above zero for held-out teacher Top-1 supports benefit at the tested budget. Validation traces are diagnostic and never select the terminal step. The deployed inference graph is the same across conditions. This experiment does not rerun latency or peak-memory measurements.

The training parameter counts are 393,216 for rank-16 adaptation and 14,175,744 for the full update. The two trainable full blocks are invoked twice each. Gradients from the two uses accumulate into the same parameter object and each tensor appears only once in the optimizer. Both arms must pass a fresh model rebuild with terminal tensors and validation-logit replay.

```bash
for seed in 4201 4202 4203 4204 4205; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_global_trajectory \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
    runs/gpt2-full-middle-new "$seed" --fixed-step --full-middle
done
python -m ard6.verify_gpt2_global_trajectory \
  runs/gpt2-full-middle-new evidence/p7-gpt2-multiple-rivals \
  --additional-previous evidence/p7-gpt2-directional-coverage \
  --additional-previous evidence/p7-gpt2-directional-distill \
  --additional-previous evidence/p7-gpt2-global-trajectory \
  --additional-previous evidence/p7-gpt2-checkpoint-control \
  --additional-previous evidence/p7-gpt2-latest-boundary \
  --additional-previous evidence/p7-gpt2-suffix-sensitivity \
  --fixed-step --full-middle
```

## Results

All five trials completed. No exact test window matched the seven archived antecedent studies, and no train, validation or test identities overlapped within a trial. One test window from seed 4202 recurred in seed 4204. The raw records retain both, and the primary Top-1, Top-100 and accuracy aggregates keep the earlier occurrence. Seed 4204 contributes 368 test token positions instead of 384. The full-window Top-1 comparison yields the same conclusion. KL, state-error and greedy-generation aggregates retain the original full windows.

| Terminal fitting procedure | Training teacher Top-1 | Validation teacher Top-1 | Test teacher Top-1 | Corpus token accuracy | Test teacher KL |
|---|---:|---:|---:|---:|---:|
| Rank 16, 0.001 | 26.93% | 24.58% | 27.09% | 8.68% | 2.0043 |
| Full middle, 0.00003 | 27.14% | 25.21% | 27.09% | 8.36% | 2.0179 |
| Full middle, 0.0001 | 29.11% | 24.90% | 28.10% | 8.94% | 2.0439 |

The primary test Top-1 contrast was −0.0023 pp [−3.13, +3.12] using paired 95% t intervals. The higher rate changed test Top-1 versus rank 16 by +1.01 pp [−1.45, +3.46], while its training agreement changed by +2.19 pp [−0.26, +4.64]. The higher rate changed test Top-1 versus the lower rate by +1.01 pp [−2.71, +4.73]. The higher-rate condition had the smallest training KL of the fitted arms (1.9052 versus 1.9446 for rank 16) but the largest mean test KL. This pattern is consistent with optimizing training decisions more strongly, with uncertain validation and test transfer. The confidence intervals do not establish an advantage from updating the full middle weights at this budget.

The frozen student on the same unique windows reached 22.95% teacher Top-1. The teacher's corpus token accuracy was 22.61%. Neither the 99% teacher agreement nor the 0.5 pp accuracy-loss goal was met. Mean WikiText greedy prefix was 0.350, 0.350 and 0.358 tokens in arm order. Hand-written prompt prefixes were 0.52, 0.24 and 0.40 tokens. Cached and uncached choices matched at all 144 WikiText and 30 hand-written prompt positions per seed and condition, with a maximum logit deviation of 0.000134. Each exported graph retained 67,736,832 unique parameters and the same two tied pairs. Full optimization raised the trainable count by about 36-fold.

Execution used Linux on AMD EPYC 9V74, Python 3.12.14, PyTorch 2.16.0+cpu, Transformers 4.57.6, eager attention and float32. Five concurrent seed processes each used one PyTorch, OMP and MKL thread under a four-CPU quota. CPU frequency readings and CUDA were unavailable. Mean fitting times under contention were 72.0, 80.4 and 96.7 seconds. The fit duration excludes the terminal full-training-split scoring pass. This study did not measure deployment latency or peak memory again.

Short training with small window coverage can create different transfer behavior from a longer pass over distinct windows. The next test should hold the full tied graph and optimizer fixed while comparing repeated exposure against more distinct training windows at the same extended update count. Validation and held-out test remain independent. This would test whether the retained training-to-evaluation gap can be reduced without changing the deployment topology.

[Raw trials, paired statistics and figures](../evidence/p7-gpt2-full-middle).

![Terminal train, validation and test teacher agreement](../evidence/p7-gpt2-full-middle/capacity-transfer.png)
