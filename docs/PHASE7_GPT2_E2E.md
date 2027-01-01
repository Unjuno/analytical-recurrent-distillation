# GPT-2 end-to-end continuation distillation

Recreate the five trained student pairs from the preceding stage using the same pinned model, WikiText-2 partitions, seeds 1701–1705 and 24 local updates per group. Continue each with a second set of rank-16 factors attached to the already folded projections. For 12 updates at learning rate 0.001 and batch size two, propagate gradients through all six stages and minimize temperature-two output cross-entropy with the teacher. The teacher supplies offline target logits on the original tokens. In contrast to stage-local fitting, the inputs to deeper blocks are the student's actual activations. Select by validation temperature-two KL at steps 0, 4, 8 and 12. Factor corrections are fused back into the original matrices with a numerical equivalence check.

The hypothesis is that local state reconstruction leaves systematic errors after composition that can be reduced by training the whole student on output fidelity. The paired comparison before and after continuation measures the change attributable to the additional procedure. It does not isolate objective from extra optimization, and the untied control has twice as many adapter parameters. The small data budget, overlapping per-seed windows and fixed prompts limit generalization. Report held-out next-token NLL and teacher agreement, full versus cached differences along the same trajectory, and free greedy prefix agreement. The deployment graph does not include adapters or the teacher.

```bash
for seed in 1701 1702 1703 1704 1705; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_e2e \
    runs/gpt2-source runs/wikitext2 runs/gpt2-e2e-new "$seed"
done
```

Source files and checksums are in [the local distillation protocol](PHASE7_GPT2_DISTILL.md). Add `--save-weights` for local folded checkpoint files.

## CPU resource comparison

Separately time the zero-shot models from the GPT-2 baseline, whose graph and deployed parameter shapes match the folded students here. The timed weights are the untrained control weights. Use one CPU thread, batch sizes 1, 8, 32 and 128 and a synthetic length-16 input. Produce the final-position logits only in both prefill and a single cached decode step. For each case, interleave model order over seven samples after two warmups. Cached timing includes a shallow metadata copy and appending one token, with the prior cache contents held constant across samples. The memory estimate includes weights, buffers, the prior KV cache and dispatch-observed tensor temporaries. It excludes backend workspace, allocator overhead and process RSS. Save the raw per-call timing samples and cached tensor bytes. This is a one-host resource comparison, independent of the quality evaluation.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.bench_gpt2 runs/gpt2-source runs/gpt2-resources
python -m ard6.verify_gpt2_e2e evidence/p7-gpt2-e2e evidence/p7-gpt2-distill
```

## End-to-end fidelity results

The regenerated local controls matched all prior held-out Top-1 predictions and reproduced the three reported metrics within numeric tolerance. The 17-token train, validation and test windows had no exact cross-split duplicates within any seed. The comparison still uses the same five samples as the local experiment, so it is paired evidence rather than a fresh confirmation.

| Condition | Teacher Top-1 | NLL (nats/token) | KL (nats/token) | Matching greedy prefix (tokens) |
|---|---:|---:|---:|---:|
| Untied local | 8.33% | 8.59 | 3.66 | 0.20 |
| Untied plus end-to-end | 7.40% | 8.27 | 3.36 | 0.20 |
| Shared local | 10.52% | 8.88 | 3.97 | 0.40 |
| Shared plus end-to-end | 8.70% | 8.44 | 3.51 | 0.12 |

The shared change in agreement was −1.82 pp (descriptive paired 95% interval −5.89 to +2.24 pp). Its NLL changed by −0.44 nats/token (−0.81 to −0.07) and KL by −0.45 nats/token (−0.84 to −0.06). The local controls received fewer total updates, so the result isolates the complete continuation procedure and does not isolate replacing the objective at equal compute. Across seeds the held-out distribution metrics improved, while first-choice agreement and free decoding did not. All 200 generated positions per architecture retained identical cached/full Top-1. Maximum absolute logit discrepancies were 1.68e−4 for untied and 1.53e−4 for shared.

![Paired fidelity and generation results](../evidence/p7-gpt2-e2e/paired.png)

[Raw trials and paired intervals](../evidence/p7-gpt2-e2e).

## CPU resource results

The 24 configurations span three models, four batch sizes and two operations. The shared graph was faster than the teacher in all cases. At batch 128, shared prefill was 2.09× faster and the cached token step 1.83× faster. Estimated peak tensor storage fell from 795.2 to 458.3 MB for prefill and from 829.0 to 421.3 MB for the cached step. The lengths are the same, so cached tensor bytes drop from 151.0 to 75.5 MB at batch 128. At batch one the prefill and cached steps were 1.81× and 1.64× faster. All MB units here are decimal.

The shared serialized zero-shot checkpoint measured 242.6 MB versus 497.8 MB for the teacher. MAC estimates count dense attention projections, score/value products, FFN projections and the single final-position vocabulary readout. The reduced model retained 51.4% of the teacher's per-sequence MACs at prefill and 65.6% in cached decode for these lengths. The latter reflects the unchanged vocabulary readout. Estimated FLOPs are twice MACs. These fixed-length measurements use one host and seven samples per cell. They do not include tokenization, variable-length serving overhead or system peak memory, and the zero-shot student graphs used for timing do not meet the quality criterion.

[Raw CPU resource measurements and environment](../evidence/p7-gpt2-resources).
