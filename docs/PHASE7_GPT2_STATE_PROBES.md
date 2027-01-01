# Affine probes of recurrent GPT-2 states

Test whether an affine readout can recover teacher token candidates missing from the frozen six-call student's final Top-100. Compare states immediately after the first shared pair (block call 3), after the second shared pair (call 5), and after the end block (call 6). Use the student's existing final LayerNorm to normalize the two intermediate states. All three probes have identical capacity and use the same frozen tied vocabulary projection. The unmodified final readout is also scored. These are offline probes of existing representations. They do not define a deployment student that exits early. There is no feedback from the teacher during held-out scoring.

Each probe predicts the teacher's post-LayerNorm final state with an affine map. Center the training matrices X and Y and solve
$W=(X^TX/n+\lambda dI)^{-1}X^TY/n$, where d is the mean diagonal of $X^TX/n$. The bias is the target mean minus the mapped source mean. Each fit has 768×768 weights and 768 biases. Select λ from 0.01, 0.1, 1 and 10 by validation hidden-state MSE. This is a closed-form probe of one function class, so poor performance can reflect limited data, the loss or representational differences that the probe cannot decode. Conversely, recovery above the final-state probe would show that the intermediate state affords a useful linear readout in this setting. It would not establish that the final state completely lost the relevant information.

Use five window seeds 2201–2205 around the same previously trained recurrent checkpoint. Each fit uses 64 official WikiText-2 training windows, 12 validation windows and 24 test windows, with 16 targets per window. Audit exact window overlap and keep all model tensors frozen. The primary statistic is teacher Top-100 recovery among positions where the unmodified student's teacher rank exceeded 100. Also report overall top-k, teacher Top-1, corpus accuracy, next-token NLL, teacher KL and hidden-state MSE. Report paired changes relative to the equal-capacity final-state probe.

```bash
for seed in 2201 2202 2203 2204 2205; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_state_probes \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
    runs/gpt2-state-probes-new "$seed"
done
python -m ard6.verify_gpt2_state_probes \
  runs/gpt2-state-probes-new evidence/p7-gpt2-decision-audit
```

[Checkpoint reconstruction](PHASE7_GPT2_BUDGET.md) and [source hashes](PHASE7_GPT2_DISTILL.md).

## Results

| Readout | Teacher Top-1 | Corpus accuracy | Overall teacher Top-100 | Missing candidates recovered into Top-100 | Existing Top-100 candidates retained |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unmodified final readout | 22.71% | 5.26% | 77.29% | 0% | 100% |
| After call 3 | 24.17% | 6.30% | 74.95% | 13.06% | 93.12% |
| After call 5 | 24.90% | 6.35% | 75.16% | 14.24% | 93.02% |
| After call 6 | 22.66% | 5.16% | 72.19% | 9.61% | 90.56% |

The baseline missed the teacher's token in its top 100 on 436 of 1,920 decisions. The call-3 probe recovered an additional 3.44 pp of these cases compared with the equal-capacity final-state probe (descriptive paired 95% t interval +1.38 to +5.51 pp). The call-5 difference was +4.62 pp (−0.97 to +10.21 pp). No probe made any baseline-missing token its first choice. Overall Top-100 fell for all three relative to the unmodified readout. The call-3 decline was 2.34 pp (−3.70 to −0.99 pp). Its Top-1 difference relative to the final-state probe was +1.51 pp (−0.38 to +3.40 pp).

The call-3 and call-5 probes achieved teacher KL of 2.345 and 2.341 nats/token, respectively, versus 2.418 unmodified and 2.507 with the final-state probe. The final-state probe achieved the lowest hidden-state MSE among probes (3.223 versus 3.298 and 3.235). Thus the hidden-state fit criterion and token-distribution fidelity gave different orderings. The results show some useful rank information accessible from intermediate states under the tested readout, with simultaneous losses in baseline candidates. They do not establish that the information is absent from final states or that a learned deployment router can select when to trust a probe.

No exact test window repeated across the five sets or the preceding decision audit. Within each fit there were no exact duplicates across the official train, validation and test partitions. The pinned teacher and student tied vocabulary weights were verified equal. All measurements use one checkpoint on CPU, with no real-time or memory claims for the probe. [Raw ranks, validation traces and paired summaries](../evidence/p7-gpt2-state-probes).
