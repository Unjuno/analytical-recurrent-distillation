# Input-dependent residual correction in GPT-2

At the MLP of each shared middle block, replace the fixed repeated bias vector with an input-dependent residual correction. For a token whose normalized MLP input is `z ∈ R^768`, add `b ⊙ tanh(z)` to the MLP output before the residual sum. The vector `b ∈ R^768` is shared across the two uses of the block. This intervention adds four vector hyperbolic tangents, multiplications and additions per token across six block calls. It learns 1,536 parameters, matching the two [fixed-bias controls](PHASE7_GPT2_STEP_BIAS.md). The teacher is used offline only. The intervention is token-local and does not add KV slots or alter their dimensions.

The hypothesis is that input modulation yields better held-out teacher agreement than repeated additive bias under the same training and storage budget. A competing hypothesis is that the correction must mix channels or target discontinuous changes in the teacher ranking. The diagonal, bounded correction satisfies `|b_i tanh(z_i)| ≤ |b_i|` for each coordinate, and its derivative with respect to `z` is diagonal with entries `b_i (1 - tanh²(z_i))`. It cannot introduce new cross-channel interactions at the injection site. Separate outcomes are corpus NLL, teacher KL, free greedy prefix and cached/full agreement.

Reuse the matched window sets and fixed prompts from the bias experiment, along with its starting checkpoint, train/validation split, optimizer, 16 updates, sampler and validation checkpoint rule. The hypothesis was motivated by those results, so this is an exploratory matched comparison. Any apparent gain warrants fresh splits before confirmation. Inference timing and peak memory are not remeasured for this hook implementation.

```bash
for seed in 2001 2002 2003 2004 2005; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_step_bias \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
    runs/gpt2-input-modulation-new "$seed" --input-dependent
done
python -m ard6.verify_gpt2_input_modulation \
  runs/gpt2-input-modulation-new evidence/p7-gpt2-step-bias
```

The verifier checks the frozen checkpoint and window hashes against the independently audited controls. Reconstruct the fitted correction by attaching `add_biases(model, alternating=False, input_dependent=True)` and copying the recorded bias into the resulting parameter.
