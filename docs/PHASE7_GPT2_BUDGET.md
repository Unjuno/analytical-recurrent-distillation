# GPT-2 end-to-end update budget

Test whether the anchored six-call student's limited continuation budget was responsible for its low teacher fidelity. Hold architecture, initialization, corpus windows, batch order, optimizer and hard/soft mixture fixed. Extend global updates from 12 to 48 for each of the same five seeds. Run the same local fitting first. Confirm the validation trajectory through update 12 exactly matches the short run within numeric tolerance, and that local test predictions match. Re-select by validation temperature-two KL over steps 0, 4, …, 48. No test data inform selection. This probes optimization on fixed small data, not the effect of a larger training corpus.

Address cache support beyond the prior tokenwise checks by reloading the trained seed-1701 student and comparing cached four-token append with full-prefix recomputation after 16, 64 and 128 prior tokens. Test four sampled official test windows at each length and compare the 12-block teacher for cache capacity. Each recurrent invocation owns a separate cache position, although some parameters are shared. These four-token appends are teacher-forced cache checks, with the free-generation divergence evaluated separately on the prior prompt suite.

```bash
for seed in 1701 1702 1703 1704 1705; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_choice \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget-new "$seed" --calls 6 --anchored --steps 48
done
# Save the folded seed-1701 checkpoint for cache auditing.
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_choice \
  runs/gpt2-source runs/wikitext2 runs/gpt2-budget-weights 1701 --calls 6 --anchored --steps 48 \
  --weights runs/gpt2-budget/1701-anchor6-48.pt
```

[Source hashes](PHASE7_GPT2_DISTILL.md) and [matched 12-step control](PHASE7_GPT2_ANCHOR6.md).
