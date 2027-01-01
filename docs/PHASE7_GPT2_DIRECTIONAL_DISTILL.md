# GPT-2 decision-direction distillation

The [suffix diagnostic](PHASE7_GPT2_SUFFIX_SENSITIVITY.md) found that a small component of state error along the fixed teacher-winner versus student-rival margin recovered many held-out decisions when supplied by an Oracle. Here the intervention is converted to a train-only loss. The hypothesis is that a shared transformation can learn state corrections that generalize across windows. The competing hypothesis is that the useful directions depend so strongly on individual tokens that matching them on training windows has little held-out effect.

Compare two objectives from the same frozen six-call anchor, with identical tied rank-16 adapters, 48 training windows, 12 validation windows, 24 test windows, 24 AdamW updates, batch size two and matched initialization and update order. Use fresh seeds 3901–3905. Both arms use the same all-position output distillation loss plus an auxiliary coefficient of 0.25. The control uses normalized call-5 state MSE. For the directional arm, compute one normalized suffix gradient (u_j\in\mathbb{R}^{16\times768}) per training window using the fixed anchor, the last-position teacher winner and the best other anchor token. For an adapted student error (e_j=h_{s,j}-h_{t,j}), use (c(u_j^\top e_j)^2). The scalar (c) is the ratio of the anchor's mean normalized MSE to its mean squared projection, measured once on the same training windows. The two auxiliary losses start at the same mean magnitude. This does not constrain their gradient norms or objective curvature.

Use only training windows and their teacher states to compute gradient directions and the calibration. Teacher validation logits supply a recorded learning curve. Test forward and cache decoding use the folded student, with neither auxiliary projection nor the teacher in its computation. The fit performs all 24 updates and evaluation uses the predeclared terminal step. The primary endpoint is all-position teacher Top-1. Support for improvement requires a positive paired 95% t interval across seeds. Last-token Top-1 is a prespecified secondary endpoint because gradient supervision targets that position. Also report actual token accuracy, teacher KL, Top-100 recall, state error, greedy prefixes, cache equivalence and offline calibration time. The sample supports a narrow single-anchor inference and does not benchmark inference resources again.

```bash
for seed in 3901 3902 3903 3904 3905; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_global_trajectory \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
    runs/gpt2-directional-distill-new "$seed" --fixed-step --directional
done
python -m ard6.verify_gpt2_global_trajectory \
  runs/gpt2-directional-distill-new evidence/p7-gpt2-checkpoint-control \
  --additional-previous evidence/p7-gpt2-global-trajectory \
  --additional-previous evidence/p7-gpt2-latest-boundary \
  --additional-previous evidence/p7-gpt2-suffix-sensitivity \
  --fixed-step --directional
```

## Error check

For each window, (u_j) has unit Euclidean norm after flattening all positions and channels. Its projector (u_ju_j^\top) has one nonzero eigenvalue. Therefore ((u_j^\top e_j)^2\leq\|e_j\|_2^2), while an error orthogonal to (u_j) has zero projected penalty regardless of its size. Computing the loss as an inner product avoids materializing the projector. Calibration matches the initial scalar loss, and the gradient of the projected loss is confined to the chosen direction. This separates the directional intervention from an increase in rank, a changed loop count or an inference-time routing calculation. The output objective continues to cover every token position.
