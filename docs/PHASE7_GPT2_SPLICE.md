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

## Results

| Restored teacher span | Calls | Teacher Top-1 | NLL (nats/token) | Teacher KL (nats/token) | Mean greedy prefix |
|---|---:|---:|---:|---:|---:|
| Neither, trained student | 6 | 23.02% | 7.37 | 2.37 | 1.00 |
| Early | 9 | 35.10% | 6.33 | 1.34 | 1.20 |
| Late | 9 | 20.47% | 7.76 | 3.04 | 0.80 |
| Both, teacher | 12 | 100% | 5.20 | 0.00 | 8.00 |

The early restoration improved agreement by 12.08 pp versus the student across paired evaluation sets (descriptive 95% interval +9.99 to +14.17). Late restoration decreased it by 2.55 pp (−4.25 to −0.85). The early and late nine-call controls differed by 14.64 pp despite the same call and parameter counts. The agreement interaction was +67.45 pp. In particular, the late teacher span improved agreement when the early span was already restored, while it hurt when the approximate early span remained. This context dependence argues against treating the two spans as independent sources of error.

Early restoration reduced normalized error at the end of the late span from 0.184 to 0.015. Late restoration reduced the final normalized-state MSE from 0.180 to 0.123 even while output agreement and NLL worsened. Coordinate-level MSE therefore did not reliably rank decisions in this comparison. These are fixed-checkpoint effects and do not show that the same preferences hold after joint training.

Cache/full Top-1 matched at all 40 decode positions per configuration. Neither nine-call hybrid approached the teacher's greedy fidelity. No deployment speed test was performed for these diagnostics. A follow-up can allocate more of the six-call student's capacity to its early span and evaluate the tradeoff after retraining.

![Restoration quality and state divergence](../evidence/p7-gpt2-splice/splice.png)

[Raw outcomes and paired differences](../evidence/p7-gpt2-splice).
