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
