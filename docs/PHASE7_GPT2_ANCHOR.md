# GPT-2 shared middle with frozen endpoint blocks

Test a stage-matched alternative to averaging all teacher blocks. Retain the first and last GPT-2 blocks verbatim and freeze them throughout adaptation. Compress the middle ten teacher blocks into three shared pairs, initialized by averaging consecutive groups of three, four and three blocks. Each pair still uses two cache slots. This gives eight total calls and five unique blocks. The preceding eight-call control had four unique blocks. End-to-end train only factors inside the six middle calls. Compare to the prior all-averaged eight-call model on the same five WikiText-2 samples and prompts. Teacher state boundaries for local fitting are 1, 3, 4, 6, 8, 10 and 11. Local fitting uses 24 updates per pair. End-to-end training uses the same 12 updates, objective and validation-KL selection as the previous model. The higher parameter count and lower number of adapted groups limit attribution of any difference to the preserved endpoints alone.

The hypothesis is that endpoint blocks matter disproportionately for projecting embeddings into a residual space and for forming the final representation before the language-model head. The alternative is that errors in middle layers dominate. Measure teacher-forced agreement, NLL, KL and greedy divergence on the same held-out windows. Measure the two trained eight-call seed-1701 checkpoints against the teacher with shared timing order, an eight-token workload and all four standard batch sizes. Audit that the reloaded endpoint weights exactly match the teacher and its test predictions reproduce the recorded seed.

```bash
for seed in 1701 1702 1703 1704 1705; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_choice \
    runs/gpt2-source runs/wikitext2 runs/gpt2-anchor-new "$seed" --calls 8 --anchored
done
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_choice \
  runs/gpt2-source runs/wikitext2 runs/gpt2-anchor-weights 1701 --calls 8 --anchored \
  --weights runs/gpt2-anchor/1701-anchor8.pt
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.bench_gpt2 \
  runs/gpt2-source runs/gpt2-anchor-bench --shared8-weights runs/gpt2-depth/1701-shared8.pt \
  --anchor8-weights runs/gpt2-anchor/1701-anchor8.pt --length 8 --repeats 3
python -m ard6.verify_gpt2_anchor runs/gpt2-anchor-new evidence/p7-gpt2-depth \
  --checkpoint-audit runs/gpt2-source runs/wikitext2 runs/gpt2-anchor/1701-anchor8.pt
```

[Source hashes](PHASE7_GPT2_DISTILL.md) and [eight-call control](PHASE7_GPT2_DEPTH.md).

## Held-out quality

| Eight-call construction | Teacher Top-1 | KL (nats/token) | NLL (nats/token) | Mean matching greedy prefix |
|---|---:|---:|---:|---:|
| Four averaged pairs | 13.80% | 3.48 | 8.44 | 0.40 |
| Frozen endpoints and three averaged pairs | 21.72% | 2.57 | 7.60 | 0.56 |

Agreement improved in all five paired runs. The mean change was +7.92 pp (descriptive 95% interval +4.58 to +11.26 pp). Mean NLL changed by −0.84 (−1.13 to −0.55) and KL by −0.91 (−1.27 to −0.55). Free generation still diverged within the first three tokens of every prompt. The mean common prefix difference was +0.16 tokens (−0.05 to +0.37). Cached/full Top-1 matched internally at all 200 checked tokens per architecture. Maximum absolute cached/full logit error was 1.45e−4 for the frozen-endpoint construction.

This shows a measurable paired distribution and decision advantage for the combined architecture and training change. The design retains more unique blocks and changes which teacher layers are averaged, so this experiment cannot identify the effect of freezing alone. The architecture invokes eight blocks, falling short of a 50% call count reduction. Quality remains far from preserving teacher generation.

[Raw runs and paired summaries](../evidence/p7-gpt2-anchor).

## CPU resources

At batch 128 the anchored student was 1.32× faster on prefill and 1.45× faster for a cached token than the teacher. The completely averaged eight-call control was 1.69× and 1.55× faster in the same session. Its cached decode peak estimate was 399.8 MB versus 428.2 MB with frozen endpoint blocks and 678.0 MB in the teacher (decimal MB). Both eight-call models have the same KV occupancy, 50.3 MB compared with the teacher's 75.5 MB in the batch-128 tests. Serialized storage was 299.3 MB for anchored, 271.0 MB for averaged, and 497.8 MB for teacher. The anchored model was slower than the teacher in prefill at batch 1 and cached decode at batches 1 and 8. Three timings per condition on one CPU host give limited evidence about small differences in runtime, and the memory estimate excludes process RSS.

![Paired fidelity and free generation](../evidence/p7-gpt2-anchor/paired.png)

[Timing samples and checkpoint identities](../evidence/p7-gpt2-anchor-resources).
