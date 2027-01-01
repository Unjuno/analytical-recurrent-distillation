# Input-dependent residual correction in GPT-2

At the MLP of each shared middle block, replace the fixed repeated bias vector with an input-dependent residual correction. For a token whose normalized MLP input is `z ∈ R^768`, add `b ⊙ tanh(z)` to the MLP output before the residual sum. The vector `b ∈ R^768` is shared across the two uses of the block. This intervention adds four vector hyperbolic tangents, multiplications and additions per token across six block calls. It learns 1,536 parameters, matching the two [fixed-bias controls](PHASE7_GPT2_STEP_BIAS.md). The teacher is used offline only. The intervention is token-local and does not add KV slots or alter their dimensions.

The hypothesis is that input modulation yields better held-out teacher agreement than repeated additive bias under the same training and storage budget. A competing hypothesis is that the correction must mix channels or target discontinuous changes in the teacher ranking. The diagonal, bounded correction satisfies `|b_i tanh(z_i)| ≤ |b_i|` for each coordinate, and its derivative with respect to `z` is diagonal with entries `b_i (1 - tanh²(z_i))`. It cannot introduce new cross-channel interactions at the injection site. Separate outcomes are corpus NLL, teacher KL, free greedy prefix and cached/full agreement.

Reuse the matched window sets and fixed prompts from the bias experiment, along with its starting checkpoint, train/validation split, optimizer, 16 updates, sampler and validation checkpoint rule. The hypothesis was motivated by those results, so this is an exploratory matched comparison. Any apparent gain warrants fresh splits before confirmation. A separate CPU session benchmarks the reconstructed seed-2001 fit, chosen by seed order, together with the unmodified student and teacher.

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

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.bench_gpt2 \
  runs/gpt2-source runs/gpt2-input-modulation-cpu-new \
  --anchor6-weights runs/gpt2-budget/1701-anchor6-48.pt \
  --input-modulation-fit evidence/p7-gpt2-input-modulation/2001.json \
  --length 8 --repeats 5
```

The benchmark retains the existing dense-MAC/FLOP convention. Trial records separately count the elements undergoing tanh, multiplication and addition. Peak tensor estimates exclude process RSS and backend workspaces.

## Quality results

| Correction | Teacher Top-1 | Next-token NLL | Teacher KL | Mean matching greedy prefix |
| --- | ---: | ---: | ---: | ---: |
| None | 22.29% | 7.486 | 2.350 | 1.00 |
| Repeated bias | 23.91% | 7.165 | 2.134 | 0.36 |
| Alternating bias | 22.29% | 7.327 | 2.232 | 1.00 |
| Input modulation | 23.44% | 7.319 | 2.207 | 1.00 |

Relative to repeated bias, input modulation changed teacher agreement by −0.47 pp (descriptive paired 95% t interval −4.11 to +3.17 pp). NLL increased by 0.155 nats/token (+0.103 to +0.207) and KL by 0.073 (+0.057 to +0.088). The mean matching prefix was longer by 0.64 tokens (+0.43 to +0.85), matching the unmodified and alternating students. The per-prompt greedy prefixes stayed at one, one, two, zero and one tokens in every fit. Only 18 of 25 complete six-token continuations exactly matched the unmodified student's continuation. The baseline and both equal-capacity controls leave the 99% teacher agreement goal open. The result does not establish a gain from the tested modulation over fixed repeated bias.

The five modulation fits selected step 16 and matched all 150 cached/full Top-1 decisions internally. Largest absolute cache/full logit deviation was 1.91e−4. Wall time per fit was 34.4–41.0 seconds in parallel, single-threaded CPU runs. [Trial records and paired summaries](../evidence/p7-gpt2-input-modulation).
