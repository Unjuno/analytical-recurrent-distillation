# Prompt sensitivity at fixed GPT-2 residual gains

Reconstruct each of the five final-state residual corrections from the [gain-selection experiment](PHASE7_GPT2_GENERATION_GATE.md). Verify the same ridge trace, window hashes and checkpoint, and copy its already-selected corpus and generation-constrained gains. Do not fit to or select with the new evaluation prompts. Compare both gains with the frozen six-call student.

Use 16 official WikiText-2 test windows per seed, sampled independently of the matching fit's windows. Slice the last 4, 8 or 16 tokens of the first 16 tokens in each window. This pairs prompt lengths at the same endpoint and keeps the next observed corpus token fixed. The teacher's greedy continuation is generated independently for each context. Also evaluate all four hand-written prompts in each of the five existing prompt categories. The first in each group was repeatedly used in previous evaluation and is reported separately. The remaining prompts also come from the repository's existing suite. Hand-written prompts have unequal lengths, so the comparison with WikiText combines prompt family, wording and length. Within WikiText, the length comparison holds the endpoint fixed.

Measure prefix length among six greedy tokens, first-token matching and student cached/full agreement. The primary contrast for context is the difference in the correction's paired effect at 8 or 16 tokens relative to 4. The primary prompt-family contrast is descriptive. The five data seeds vary the WikiText windows and fitted correction, but repeat the same hand-written prompts. Intervals over seeds do not estimate variation across a population of hand-written prompts. No runtime or peak-memory benchmark is performed.

```bash
for seed in 2401 2402 2403 2404 2405; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_prompt_sensitivity \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
    evidence/p7-gpt2-generation-gate runs/gpt2-prompt-sensitivity-new "$seed"
done
python -m ard6.verify_gpt2_prompt_sensitivity \
  runs/gpt2-prompt-sensitivity-new evidence/p7-gpt2-generation-gate
```

## Results

Mean number of matching tokens out of six:

| Evaluation contexts | Frozen baseline | Corpus-selected gain | Generation-constrained gain |
| --- | ---: | ---: | ---: |
| WikiText, 4 tokens | 0.563 | 0.488 | 0.488 |
| WikiText, 8 tokens | 0.313 | 0.313 | 0.313 |
| WikiText, 16 tokens | 0.188 | 0.288 | 0.288 |
| All 20 hand-written prompts | 0.600 | 0.300 | 0.370 |
| Five previously repeated hand-written examples | 1.000 | 0.680 | 0.720 |
| Other 15 hand-written examples | 0.467 | 0.173 | 0.253 |

For corpus-selected gains, the paired effect relative to the frozen model changed from −0.075 tokens at WikiText length 4 to +0.100 at length 16. The corresponding difference in effects was +0.175 tokens (descriptive paired 95% t interval −0.067 to +0.417). The data do not establish a length benefit. The teacher itself changed its first choice on 41 of 80 windows when shifting from 4 to 8 tokens, and on 41 of 80 when shifting from 4 to 16. The reference continuation depends on history even when the endpoint is held fixed.

On the fixed hand-written suite, the corpus-selected gain lost 0.300 matching tokens versus the frozen baseline (−0.416 to −0.184 across splits). The drop also occurred on the 15 examples outside the five previously repeated prompts (−0.293, interval −0.388 to −0.199). The generation constraint changed the gain in just one split, with no prefix change on that split's 48 WikiText length/prompt cases and a net gain of seven prefix tokens on its 20 hand-written cases compared to corpus-only selection. Both corrected models still averaged fewer matching tokens than the frozen model on the full hand-written suite. These observations show sensitivity to the evaluated histories; differences in prompt family and length are confounded in the hand-written versus WikiText contrast.

The 80 new WikiText windows were exactly disjoint across splits and from their respective fitted/selected windows. No condition produced a six-token match. All 2,040 cached/full choices agreed within each arm, including evaluation of identical gains where the two rules selected the same value. Maximum absolute cached/full logit difference was 2.37e−4. No inference speed or peak memory was remeasured.

![Paired changes with context length](../evidence/p7-gpt2-prompt-sensitivity/context-interaction.png)

[Raw continuations, cache checks and paired summaries](../evidence/p7-gpt2-prompt-sensitivity).
