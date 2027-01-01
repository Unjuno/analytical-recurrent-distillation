# GPT-2 paired block restoration diagnostic

Intervene on the trained six-call anchored checkpoint from seed 1701 at the 48-update budget. Teacher stages 0 and 11 are frozen source blocks. Each middle student pair replaces a span of five teacher blocks. Restore the first original teacher span (indices 1–5), the second span (6–10), both, or neither. The two single restorations have nine calls and identical topology. No training or selection follows the intervention. Each reinstated span consumes the actual upstream states of the assembled model. Verify both extreme configurations against their source logits before analysis. The hybrid configurations deliberately contain teacher blocks and are diagnostic, outside the proposed compact deployment.

Score five exact-disjoint 24-window samples from the official test split, excluding exact matches with earlier five test samples. These are evaluation sets for one fixed checkpoint, not five training seeds. Record Top-1, NLL, teacher KL and relative MSE of residual states at the matched span endpoints, plus normalized output state after final LayerNorm. Define the interaction as the both-restored score minus the early-only and late-only scores plus the neither-restored score. This measures nonadditivity in the chosen metric around this one design. Restoring a span changes both weights and sequential computation. The contrast can identify a promising span to preserve or retrain, but is not a unique causal decomposition of the full compression error. Report free greedy teacher prefix on five fixed prompts and validate each model's cache against its own full forward.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_splice \
  runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
  runs/gpt2-splice/trials.json
python -m ard6.verify_gpt2_splice runs/gpt2-splice/trials.json
```

[Source hashes](PHASE7_GPT2_DISTILL.md) and [starting checkpoint procedure](PHASE7_GPT2_BUDGET.md).
