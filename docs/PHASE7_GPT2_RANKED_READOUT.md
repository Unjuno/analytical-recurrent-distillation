# Teacher-winner ranking for the GPT-2 residual readout

Keep the frozen six-call student, tied vocabulary head and final affine residual readout. Start both trainable arms from the same hidden-state ridge residual. Use the stabilized learning rate 0.00003, 12 AdamW steps, zero weight decay and the same sequence of 32-position training batches. The soft arm uses cross-entropy against the full teacher distribution. The ranked arm adds 0.25 times a unit-margin hinge. For teacher winner y and student logits s, its per-position value is max(0, 1 + max over j ≠ y of sⱼ − sᵧ). The strongest rival is found among the student's first two candidates. When the constraint is violated, the ranking term pushes the teacher winner up and the rival down. The soft term still supervises the full vocabulary. Both models keep the same 590,592 residual parameters and one vocabulary projection during inference.

Select checkpoints from steps 0, 3, 6, 9 and 12. For both trainable arms reject validation KL above the ridge reference, then maximize teacher Top-1 agreement, then prefer lower KL and earlier steps. An unchanged ridge is always feasible. The hypothesis is that a direct ranking term converts some of the stabilized output objective's candidate coverage into teacher Top-1 gains. A competing hypothesis is that differences in greedy choice depend on histories or larger upstream changes, and local ranking can instead hurt distribution fit or free generation. Run five new split seeds 2901–2905 with 64 training, 12 validation and 24 test windows from official WikiText-2 partitions. Measure paired teacher Top-1, Top-100, supervised accuracy, NLL, KL, and greedy prefix on corpus and fixed hand-written prompts. The teacher is used offline only. Compare inference-hook output against the direct calculation, then cached against full decisions. Inference timing and peak memory are not repeated.

```bash
for seed in 2901 2902 2903 2904 2905; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_stable_readout \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
    runs/gpt2-ranked-readout-new "$seed" --ranking
done
python -m ard6.verify_gpt2_stable_readout \
  runs/gpt2-ranked-readout-new evidence/p7-gpt2-stable-readout --ranking
```

## Results

| Readout | Teacher Top-1 | Teacher in Top-100 | Teacher KL | WikiText mean greedy prefix | Hand-written mean greedy prefix |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial ridge | 26.72% | 79.79% | 1.924 | 0.358 | 0.52 |
| Soft distribution | 26.77% | 81.46% | 1.868 | 0.333 | 0.56 |
| Soft distribution and ranking | 26.87% | 82.03% | 1.872 | 0.383 | 0.48 |

Adding ranking changed teacher Top-1 by +0.10 pp (descriptive paired 95% t interval −1.35 to +1.56 pp), Top-100 by +0.57 pp (−0.41 to +1.55 pp) and KL by +0.004 nats/token (−0.045 to +0.053). It recovered 58 teacher decisions missed by the soft condition and broke 56 decisions that condition had matched, leaving a net gain of two of 1,920 positions. Every recovered teacher token was already in the soft model's Top-100. Both trained readouts lowered teacher KL relative to ridge, but ranking did not establish an additional agreement or distribution benefit. All five ranked runs selected nonzero checkpoints. Four of five soft runs did.

The paired greedy-prefix change relative to soft was +0.05 tokens on WikiText (−0.02 to +0.12) and −0.08 on the five hand-written prompts (−0.30 to +0.14). The hand-written interval describes variation across fits on the same prompts. All 870 cached/full choices agreed internally in each arm, with maximum absolute logit difference 1.37e−4. No exact test window repeated across the five splits or overlapped the preceding small-rate study's test sets. These results do not support a viable 99%-agreement model. [Raw trials, validation traces and paired summaries](../evidence/p7-gpt2-ranked-readout).
