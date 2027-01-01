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
