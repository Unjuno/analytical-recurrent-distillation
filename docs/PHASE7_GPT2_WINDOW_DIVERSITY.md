# Distinct training windows versus repeated exposure

Hold the shared-middle rank-16 update, the frozen six-call backbone, optimizer, loss, and 24-update budget fixed. For each fresh WikiText-2 split seed 3201–3205, draw an ordered, seed-specific permutation of the training pool. Both branches use its first 24 windows in identical order over their first 12 updates. In updates 13–24, the repeated arm presents those same 24 windows again in shuffled order. The novel arm presents windows 25–48 from the original permutation, shuffled using the same index permutation. Both arms see 48 window presentations, with 24 versus 48 distinct token windows at the end of training. Teacher labels are cached offline. Each branch starts from the same checkpoint and adapter initialization.

Carry the identical 12-update prefix as a reference. At both horizons apply the [same KL guard and validation Top-1 selection](PHASE7_GPT2_MIDDLE_EXPOSURE.md). The 24-update budgets match, while chosen checkpoints may differ. Record the distinct exposures through the chosen checkpoint as well as those drawn by the end of the full run. This study compares novelty and repetition schedules; it does not control which individual examples are seen after the branch point. Five paired seeds vary that assignment. Reusing teacher labels for repeated windows reduces unique supervision queries relative to novel windows, despite the equal update and presentation budgets.

Measure teacher Top-1 as the primary outcome, along with Top-100, corpus accuracy, KL, NLL and greedy prefix on test WikiText and fixed hand-written prompts. The hypothesis is that diversity broadens held-out coverage. The alternative is that revisiting labels already seen makes more effective use of short optimization. Preserve the same shared parameter identity, six block calls and cache slots after folding. Inference latency and peak memory are not remeasured.

```bash
for seed in 3201 3202 3203 3204 3205; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_middle_exposure \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
    runs/gpt2-window-diversity-new "$seed" --diversity
done
python -m ard6.verify_gpt2_middle_exposure \
  runs/gpt2-window-diversity-new evidence/p7-gpt2-middle-exposure --diversity
```
