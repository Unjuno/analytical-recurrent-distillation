# Step-specific residual bias in GPT-2

Keep the two recurrent middle block pairs, both endpoint blocks, and all existing weights from the frozen seed-1701 six-call student. For each pair learn one 768-dimensional vector `b`, added to the MLP output just before its residual sum. Compare no bias, repeated `+b,+b`, and alternating `+b,-b`. Both trained arms have 1,536 new parameters and four vector additions per token. Alternation isolates a zero-mean step contrast at equal capacity. Its two offsets are constrained to be opposites. It preserves the same parameter objects for both applications of each shared transform and retains separate KV slots. Hooks are the research implementation and their latency is not measured.

For a shared block map `F` on `L×768` states, let `B` broadcast a length-768 bias over all `L` token positions. Its biased two-call output is `F(F(h)+Bb)+sBb`, where `s=1` for repeated and `s=-1` for alternating. At `b=0` the first-order state change is `[J_F(F(h))+sI]Bb`. It is exact for affine `F`. If the second application locally behaves like the identity along the bias direction, alternation cancels to first order while the repeated offset doubles. Away from that regime the two patterns can produce different downstream changes even at equal parameter count. The experiment tests the full nonlinear model and does not use the Jacobian during inference.

The hypothesis is that the two applications serve different state transformations, so an equal-capacity signed offset can improve held-out teacher Top-1 and greedy-prefix fidelity relative to the repeated offset. The alternative is that the residual error is mainly input dependent and neither bias pattern will recover it. The primary test is paired Top-1 on the official WikiText-2 test split. NLL, KL, greedy prefixes from five fixed prompts and internal cache agreement are separate outcomes. Seeds 2001–2005 sample train, validation, and test windows within their official partitions around one frozen checkpoint. The bias starts at zero and is fitted with batch size 2, 16 AdamW updates at learning rate 0.03 without decay, and teacher-distribution cross-entropy. Checkpoints at steps 0, 4, 8, 12, 16 are selected by validation KL. No test signal participates in selection.

```bash
for seed in 2001 2002 2003 2004 2005; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_step_bias \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
    runs/gpt2-step-bias-new "$seed"
done
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.verify_gpt2_step_bias \
  runs/gpt2-step-bias-new --audit-windows runs/gpt2-source runs/wikitext2
```

[Checkpoint reconstruction](PHASE7_GPT2_BUDGET.md) and [source hashes](PHASE7_GPT2_DISTILL.md).

To reconstruct a fitted arm, load the starting state into the anchored six-call model, attach the appropriate bias pattern with `add_biases`, and copy the recorded `training.bias` tensor into the returned parameter. The same base checkpoint and tensor are sufficient without training or a teacher at inference time.

## Results

| Bias pattern | Teacher Top-1 | Next-token NLL | Teacher KL | Mean matching greedy prefix |
| --- | ---: | ---: | ---: | ---: |
| None | 22.29% | 7.486 | 2.350 | 1.00 |
| Repeated | 23.91% | 7.165 | 2.134 | 0.36 |
| Alternating | 22.29% | 7.327 | 2.232 | 1.00 |

Alternating relative to repeated changed Top-1 by −1.61 pp (descriptive paired 95% t interval −5.54 to +2.32 pp), increased NLL by 0.162 nats/token (+0.084 to +0.240), and increased KL by 0.098 (+0.068 to +0.128). Matching greedy prefix was 0.64 tokens longer (+0.43 to +0.85), matching the unmodified student's mean. The paired prefix interval describes variation across calibration fits on the same five prompts. All fits selected step 16. No variant matched more than two tokens on any prompt, and all variants missed 99% Top-1. The repeated bias improved distribution fidelity over the frozen baseline while worsening free generation. The alternating bias also improved distribution fidelity over the baseline and preserved its mean prefix on these prompts.

Each arm matched all 150 cached/full Top-1 decisions internally, with maximum absolute logit deviation below 2.0e−4. The arms have equal cache occupancy. Each biased model has 67,738,368 parameters versus 67,736,832 in the baseline. The fits took 26.8–47.7 seconds on one-thread CPU jobs running in parallel on AMD EPYC 9V74, PyTorch 2.16.0+cpu and Transformers 4.57.6, float32 eager execution. The fit wall times exclude teacher labeling and include hardware contention. No latency or peak-memory comparison was measured for the hooks.

![Paired Top-1 and generation outcomes](../evidence/p7-gpt2-step-bias/paired.png)

[Raw trials, split audit and paired summaries](../evidence/p7-gpt2-step-bias).
