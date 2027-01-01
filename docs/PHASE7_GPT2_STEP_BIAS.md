# Step-specific residual bias in GPT-2

Keep the two recurrent middle block pairs, both endpoint blocks, and all existing weights from the frozen seed-1701 six-call student. For each pair learn one 768-dimensional vector (b), added to the MLP output just before its residual sum. Compare no bias, repeated (+b,+b), and alternating (+b,-b). Both trained arms have 1,536 new parameters and four vector additions per token. Alternation isolates a zero-mean step contrast at equal capacity; it cannot independently fit a common and a step-varying shift. It preserves the same parameter objects for both applications of each shared transform and retains separate KV slots. Hooks are the research implementation and their latency is not measured.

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
