# Greedy-prefix-constrained GPT-2 residual gain selection

Keep the six-call student's final-state residual readout from the [previous experiment](PHASE7_GPT2_RESIDUAL_READOUT.md). The final-state arm was selected for this experiment because its earlier Top-1 was comparable to the call-3 arm and it does not need to retain an intermediate activation. Fit the same ridge correction on 64 WikiText-2 training windows and select the ridge penalty by hidden-state MSE on 12 validation windows. Compare two selection rules on the same α grid (0, 0.125, 0.25, 0.5 and 1). Both enforce the frozen student's validation Top-100 candidate coverage, then maximize teacher Top-1 with KL and smaller α as tie breakers. The generation-constrained rule additionally requires the sum of greedy matching-prefix lengths on validation prompts to be at least the frozen student's sum. The gain is selected once offline. Deployed inference requires no teacher or prompt evaluation to select the gain.

For each of five seeds 2401–2405, take the first eight tokens of each of the 12 official validation windows as a generation prompt. These are the same validation windows used by the teacher-forced rule. Evaluate on the first eight tokens of each of 24 official test windows, unrelated to the fixed hand-written prompt set used before. Test prompts are held out from fitting and gain selection. Check prompt-token and entire-window hashes across the official train, validation and test partitions. Generate six tokens greedily; the matching prefix ends at the first disagreement with the teacher. Record both mean prefix and first-token agreement, as well as teacher-forced corpus metrics and cached/full Top-1 agreement. The teacher is used offline only.

The hypothesis is that the added constraint can reject gains that break free generation while retaining some of the corpus gains. The alternatives are that the constraint mostly chooses α=0 or that the apparent validation preservation does not transfer. Paired intervals summarize five split sets from one checkpoint. The test does not benchmark runtime or peak memory.

```bash
for seed in 2401 2402 2403 2404 2405; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_generation_gate \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
    runs/gpt2-generation-gate-new "$seed"
done
python -m ard6.verify_gpt2_generation_gate \
  runs/gpt2-generation-gate-new evidence/p7-gpt2-residual-readout
```

## Results

| Selection rule | Teacher Top-1 | Teacher in Top-100 | First generated token match | Mean matching greedy prefix |
| --- | ---: | ---: | ---: | ---: |
| Frozen baseline | 21.51% | 77.50% | 18.33% | 0.242 |
| Corpus validation | 28.80% | 79.64% | 28.33% | 0.383 |
| Corpus and generation validation | 27.55% | 79.11% | 25.00% | 0.333 |

The greedy constraint altered gain selection in only one split. Seed 2402 selected 0.125 instead of 1.0, preserving the validation prefix sum of four tokens across 12 prompts. On its 24 held-out prompts the constrained gain lost six matching tokens in total compared with the corpus gain. Across all 120 prompts, the new rule improved one prefix and shortened four. Relative to corpus-only selection, mean prefix changed by −0.050 tokens (descriptive paired 95% t interval −0.189 to +0.089), and teacher Top-1 by −1.25 pp (−4.72 to +2.22 pp). Most of the paired observations are exact ties because the gain choices matched. This constraint did not demonstrate improved token generation on test.

The constrained readout still exceeded the frozen baseline by +6.04 pp teacher Top-1 (+2.02 to +10.06), while the mean prefix difference was +0.092 tokens (−0.001 to +0.184). No prompt yielded a six-token match in any condition. The corpus rule yielded longer mean prefixes than the frozen model on this corpus prompt set, whereas a prior experiment saw a regression on five fixed prompts. The study changed both window seeds and prompts, so it does not separate these sources of variation. The measured teacher-forced Top-1 still falls far short of 99%.

All 720 cached/full choices agreed within each arm and the maximum absolute discrepancy was 1.45e−4. Cache occupancy matched the baseline. No test prompt repeated across the five split sets. Two exact full test windows also occurred in the preceding study's test sets, and no exact prompt or window repeated across partitions within a fit. [Raw trials, validation continuations and paired summaries](../evidence/p7-gpt2-generation-gate).
