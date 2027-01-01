# Direct output supervision of the GPT-2 residual readout

Freeze the six-call checkpoint and the tied vocabulary head. Start both conditions from the same final-state ridge residual and optimize the same 768×768 affine weight and 768 biases. The hidden condition minimizes mean squared error against the teacher final state. The output condition minimizes cross-entropy against the teacher's full soft next-token distribution through the frozen vocabulary head. These objectives differ in which hidden-state directions they penalize. With fixed head matrix E and teacher probabilities p, the output loss gradient with respect to the corrected state is Eᵀ(q−p), where q is the current predicted distribution. It can prioritize distribution agreement over proximity in hidden coordinates.

Use the same 12 AdamW updates, learning rate 0.0003, zero weight decay, 32 uniformly sampled training positions per update and deterministic sampler in both arms. The hidden regression does not require a vocabulary projection during its update. Equal updates therefore do not mean equal offline compute. At steps 0, 3, 6, 9 and 12 select the checkpoint with most teacher Top-1 matches on validation, then lower teacher KL and earlier step. Keep unchanged ridge as a third control. The gain is fixed to one and all deployed arms use the same six calls, affine readout and single vocabulary projection.

Use five window splits, seeds 2701–2705, each with 64 official training, 12 validation and 24 test windows. The primary outcome is paired held-out teacher Top-1 between output and hidden training. Also record candidate coverage, true next-token accuracy and NLL, teacher KL, and mean greedy prefix on 24 test WikiText prompts and five fixed hand-written examples. Check cached/full consistency against the same continuation history. All teacher use is offline. No runtime or peak-memory benchmark is conducted.

```bash
for seed in 2701 2702 2703 2704 2705; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_output_readout \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
    runs/gpt2-output-readout-new "$seed"
done
python -m ard6.verify_gpt2_output_readout \
  runs/gpt2-output-readout-new evidence/p7-gpt2-hidden-routing
```

## Execution record

The first launch of each seed stopped at the output loss: the fixed head tensor was created in inference mode and PyTorch rejected saving it for backward. The corrected code clones that head outside inference mode before optimization, retaining its values and keeping it frozen. The five first-launch logs are preserved. These launches produced no held-out outcomes.

## Results

| Readout | Teacher Top-1 | Teacher KL | Next-token NLL | WikiText mean greedy prefix | Hand-written mean greedy prefix |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial ridge | 26.09% | 2.018 | 7.041 | 0.467 | 0.44 |
| Hidden-state continuation | 25.83% | 2.026 | 7.044 | 0.442 | 0.36 |
| Output-distribution continuation | 26.09% | 2.071 | 7.111 | 0.492 | 0.44 |

Output supervision changed teacher Top-1 by +0.26 pp versus hidden supervision (descriptive paired 95% t interval −2.22 to +2.74 pp) and by 0.00 pp versus initial ridge (−2.29 to +2.29 pp). Compared with hidden continuation, teacher KL changed by +0.045 nats/token (−0.036 to +0.126), and mean greedy prefix by +0.05 on WikiText (−0.06 to +0.16) and +0.08 on the five hand-written prompts (−0.20 to +0.36). These fits did not show a clear gain from direct output supervision. The 99% target remains unmet.

The validation Top-1 rule selected step zero in three output runs and step 12 in the other two. Both step-12 selections improved validation Top-1 by exactly one out of 192 positions, while worsening validation KL. Validation KL alone preferred step zero in all five output runs. The observed failure could reflect the fixed update size or overfitting the sampled tokens. It does not establish that the output objective is ineffective at other step sizes or with explicit regularization around the ridge solution. The continuation took 10.3–14.5 seconds for hidden supervision and 18.4–24.4 seconds for output supervision in concurrent single-thread CPU jobs. These wall times include validation passes and exclude collection and initial ridge fitting.

All 870 cached/full Top-1 comparisons agreed in each arm, with largest absolute logit discrepancy below 8.4e−5. No test windows repeated within this study. One test window overlapped the preceding hidden-router test sets. Each pair shares one checkpoint and the same five hand-written prompts. The initial failure logs and all successful retry trials are linked below. [Raw trials, validation traces and paired estimates](../evidence/p7-gpt2-output-readout).
