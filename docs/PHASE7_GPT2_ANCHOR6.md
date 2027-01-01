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
