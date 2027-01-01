# GPT-2 six-call student with frozen endpoints

Preserve the teacher's first and last blocks verbatim and use two shared pairs in the middle. Each pair is initialized by averaging five consecutive teacher blocks. Local target boundaries are 1, 4, 6, 9 and 11. Six calls cut the teacher's block call count and theoretical fixed-length cache size in half. With four unique blocks, this design uses one more unique block than the all-averaged six-call control and one fewer than the anchored eight-call model.

Compare to both controls on identical WikiText-2 window seeds 1701–1705 and the same five greedy prompts. Use the same 24 local steps per pair, hard/soft output objective, 12 end-to-end updates and validation selection. There are two trained pairs here versus three in either control, so the comparisons are matched per pair and in global update count, not in total local compute. The first and last blocks receive no adapters. Each repeated block uses independent KV for each call. Timing compares the two trained six-call checkpoints and teacher in one CPU session, using eight-token inputs, two warmups and three interleaved samples per condition at batches 1, 8, 32 and 128.

The hypothesis is that the endpoint benefit can carry over with only two middle pairs. The alternative is that the larger compression span is the limiting factor once the endpoints are fixed. Prompt reuse and the small held-out sample limit generalization.

```bash
for seed in 1701 1702 1703 1704 1705; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_choice \
    runs/gpt2-source runs/wikitext2 runs/gpt2-anchor6-new "$seed" --calls 6 --anchored
done
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_choice \
  runs/gpt2-source runs/wikitext2 runs/gpt2-anchor6-weights 1701 --calls 6 --anchored \
  --weights runs/gpt2-anchor6/1701-anchor6.pt
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.bench_gpt2 \
  runs/gpt2-source runs/gpt2-anchor6-bench --shared-weights runs/gpt2-choice/1701-shared.pt \
  --anchor6-weights runs/gpt2-anchor6/1701-anchor6.pt --length 8 --repeats 3
python -m ard6.verify_gpt2_anchor6 runs/gpt2-anchor6-new evidence/p7-gpt2-choice \
  evidence/p7-gpt2-anchor --checkpoint-audit runs/gpt2-source runs/wikitext2 \
  runs/gpt2-anchor6/1701-anchor6.pt
```

[Source hashes](PHASE7_GPT2_DISTILL.md) and [eight-call anchor control](PHASE7_GPT2_ANCHOR.md).

## Held-out fidelity

| Model | Teacher Top-1 | NLL (nats/token) | Teacher KL (nats/token) | Mean matching greedy prefix |
|---|---:|---:|---:|---:|
| Six calls, fully averaged | 11.51% | 8.57 | 3.62 | 0.32 |
| Six calls, frozen endpoints | 17.50% | 7.90 | 2.92 | 0.44 |
| Eight calls, frozen endpoints | 21.72% | 7.60 | 2.57 | 0.56 |

Compared with the fully averaged six-call student, freezing endpoints changed teacher agreement by +5.99 pp (descriptive paired 95% interval −3.24 to +15.21). NLL and KL improved in all five paired runs. Compared with anchored8, mean agreement fell by 4.22 pp (−10.92 to +2.48). The results show a remaining tradeoff: halving calls and KV capacity retained part of the average endpoint gain, while teacher generation fidelity remained low. The frozen six-call student had identical cached and full-prefix Top-1 at all 200 measured generated token positions. Exact-match prefixes remain much shorter than eight tokens. The protocol reuses the same small test samples and prompts and does not support population-level claims.

[Five seed records and paired intervals](../evidence/p7-gpt2-anchor6).

## CPU resource measurements

At batch 128, anchored six-call prefill and cached decode ran 2.33× and 1.38× faster than the teacher, compared with 2.11× and 1.62× for the all-averaged six-call control in the same session. The anchored student was faster than the teacher in all eight tested cases. Its cached-decode tensor peak estimate at batch 128 was 374.1 MB, versus 345.8 MB for the averaged student and 678.0 MB for the teacher. Both six-call variants used 37.7 MB of KV tensors versus 75.5 MB for the teacher. Serialized sizes were 271.0 MB for anchored, 242.6 MB for averaged and 497.8 MB for the teacher.

Times use three samples per case on one CPU host. The same-session comparison still carries substantial runtime uncertainty and the faster anchored prefill does not establish a general speed advantage over the averaged construct. Memory estimates omit allocator and backend workspace. On the quality side the longest matching greedy prefix for the anchored six-call model was one token. Thus these are resource gains at unequal quality.

![Paired quality by construction](../evidence/p7-gpt2-anchor6/paired.png)

[Raw timings and measured checkpoint identity](../evidence/p7-gpt2-anchor6-resources).
