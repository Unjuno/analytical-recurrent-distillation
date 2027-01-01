# Smaller output-loss updates and validation KL guarding

The [output readout experiment](PHASE7_GPT2_OUTPUT_READOUT.md) found that the original learning rate sometimes selected a one-token validation Top-1 gain with worse KL. Refit the same affine residual on fresh WikiText-2 split seeds 2801–2805. Start both output-loss trajectories from the same ridge initialization. Keep 12 updates, the same sampled 32-token batches, AdamW without decay and the full teacher-distribution objective. Compare learning rates 0.0003 and 0.00003. Check validation at steps 0, 3, 6, 9 and 12.

For each trajectory, select maximum teacher Top-1, then lower KL and earlier step. On the smaller-rate trajectory also apply a separate rule that rejects checkpoints with validation KL above the unchanged ridge. Both small-rate readouts are selected from exactly the same candidate weights. Keep ridge as a reference. This isolates learning rate using the unconstrained selections and the KL rule using the two small-rate selections. There is no KL-guarded arm at the standard rate. If the guard always chooses the original ridge, report that as a fallback. The guard is offline and does not guarantee lower held-out KL.

Each seed samples 64 official training, 12 validation and 24 test windows. Evaluate teacher Top-1, Top-100 inclusion, labeled accuracy, NLL and teacher KL, plus six-token greedy prefix length on 24 WikiText and five existing hand-written prompts. Test the inference hook against direct hidden-space evaluation and compare cached/full decisions. The repeated hand-written prompts vary only across fitted readouts, and intervals across the five splits are descriptive. All conditions keep six calls and one vocabulary projection. Inference time and peak memory are not remeasured.

```bash
for seed in 2801 2802 2803 2804 2805; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_stable_readout \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
    runs/gpt2-stable-readout-new "$seed"
done
python -m ard6.verify_gpt2_stable_readout \
  runs/gpt2-stable-readout-new evidence/p7-gpt2-output-readout
```

## Results

| Readout | Teacher Top-1 | Teacher in Top-100 | Teacher KL | Next-token NLL | WikiText greedy prefix | Hand-written greedy prefix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial ridge | 25.99% | 78.33% | 2.015 | 7.093 | 0.317 | 0.52 |
| Standard update | 25.42% | 78.18% | 2.079 | 7.160 | 0.342 | 0.56 |
| Smaller update | 25.73% | 80.47% | 1.933 | 6.985 | 0.342 | 0.48 |
| Smaller update, validation KL guard | 25.73% | 80.47% | 1.933 | 6.985 | 0.342 | 0.48 |

Compared with the standard learning rate, the smaller rate reduced KL by 0.145 nats/token (descriptive paired 95% t interval −0.215 to −0.076) and improved teacher Top-100 coverage by +2.29 pp (+1.39 to +3.19 pp). Relative to ridge, KL fell by 0.082 (−0.103 to −0.060) and Top-100 coverage rose +2.14 pp (+1.33 to +2.94 pp). NLL fell in all five splits relative to both comparators. Teacher Top-1 changed by +0.31 pp relative to standard updates (−2.28 to +2.90 pp) and −0.26 pp relative to ridge (−2.19 to +1.67 pp). These results support distribution and candidate-coverage gains from the smaller update at the tested budget. Top-1 remains below the 99% target.

The guard chose the exact same checkpoint as unguarded selection for every split. The smaller-rate arm selected nonzero steps in all five runs. Standard selection chose step zero in two runs. WikiText greedy prefix was unchanged in the mean relative to standard updates and changed +0.025 tokens relative to ridge (−0.003 to +0.053). The five fixed hand-written prompts did not show a clear generation benefit. No complete sequence reproduction is claimed.

Each arm matched all 870 cached/full Top-1 decisions internally, with maximum absolute logit discrepancy 9.16e−5. No exact test window repeated within this study or overlapped the previous study's test sets. Training wall times were 24.7–43.6 seconds per trajectory on concurrent single-thread CPU jobs, excluding collection and initial ridge fit. No deployment timing or peak memory was measured for these readouts. [Raw decisions, validation trajectories and paired summaries](../evidence/p7-gpt2-stable-readout).
