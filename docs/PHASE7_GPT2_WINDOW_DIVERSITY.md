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

## Results

| Schedule | Teacher Top-1 | Teacher in Top-100 | Teacher KL | WikiText greedy prefix | Hand-written greedy prefix |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | 22.34% | 78.28% | 2.324 | 0.308 | 1.00 |
| Common 12-update horizon | 25.21% | 80.36% | 2.123 | 0.450 | 0.68 |
| Repeat, 24-update horizon | 25.10% | 80.63% | 2.087 | 0.417 | 0.48 |
| Novel, 24-update horizon | 26.09% | 81.09% | 2.086 | 0.525 | 0.44 |

Using novel windows changed teacher Top-1 by +0.99 pp relative to repetition (descriptive paired 95% interval −0.60 to +2.58 pp), Top-100 by +0.47 pp (−0.23 to +1.17 pp) and teacher KL by −0.001 nats/token (−0.045 to +0.044). The data do not establish a teacher-forced advantage. WikiText matching greedy prefix increased by +0.108 tokens (+0.022 to +0.195), with no split showing a regression relative to repetition. On the five repeated hand-written prompts the mean difference was −0.04 tokens (−0.58 to +0.50). Both 24-update arms were below the frozen baseline on those prompts. The improvement on WikiText does not establish a gain on other prompt families. Teacher Top-1 remains well below 99%.

The common 12-update arms produced identical validation traces, test IDs, ranks and greedy continuations. The 24-update selected models saw an average of 22.8 distinct windows with repetition and 38.4 with novelty, out of 24 and 48 actually used by the full trajectories. One split selected its shared pre-branch checkpoint in both conditions. Each arm matched all 870 cached/full Top-1 choices, and maximum absolute cache/full deviation was 4.12e−4. No exact test windows overlapped across the five current splits or the preceding exposure study. Full fit times ranged from 48.8–73.3 seconds per trajectory under concurrent CPU load. Inference resources were not remeasured.

![Paired readout fidelity before and after changing window exposure](../evidence/p7-gpt2-window-diversity/exposure.png)

[Window schedules, raw trials and paired estimates](../evidence/p7-gpt2-window-diversity).
