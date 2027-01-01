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
