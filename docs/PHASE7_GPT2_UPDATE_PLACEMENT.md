# Matched trainable budgets for GPT-2 update placement

Retain the same six-call anchored GPT-2 checkpoint and keep each pair of middle blocks shared. Compare a rank-256 update to the final hidden state with rank-16 updates on the query/key/value, attention output, and two FFN projections in each of the two shared middle pairs. The readout correction has 2×768×256 = 393,216 training parameters. The middle projections contribute 2×16×(3,072+1,536+3,840+3,840) = 393,216 training parameters, counted once per parameter object. The readout factors are multiplied into one 768×768 residual matrix at evaluation. The middle factors are folded into the existing matrices and introduce no new deployed parameters. Check that the two applications of each middle block still share all parameter objects after folding. Both variants use one vocabulary projection and retain all six calls and separate KV slots.

Both fits start with zero effective correction. The readout is a zero-update low-rank arm rather than the prior ridge-initialized affine readout, so this tests update placement at equal trainable capacity under the chosen initialization. The same seeds and batch indices are used, although factor dimensions and initial scales differ. Use 12 AdamW updates at learning rate 0.001 without decay, with 2 windows per update. Optimize soft teacher-distribution cross-entropy plus 0.25 times the [teacher-winner hinge](PHASE7_GPT2_RANKED_READOUT.md). Select validation checkpoints at steps 0, 3, 6, 9 and 12 subject to KL no worse than the frozen validation score, then maximize Top-1, breaking ties by lower KL and earlier step. The update counts match. Training FLOPs differ because the middle update differentiates through repeated transformer calls.

Use seeds 3001–3005, with 64 training, 12 validation and 24 test windows from their respective official WikiText-2 partitions. Test teacher-forced Top-1, Top-100, corpus accuracy and NLL, teacher KL, and free greedy prefixes on 24 corpus and five fixed hand-written prompts. Verify the readout hook and exact shared parameter identity, numerical folding equivalence and cached/full decisions. The primary hypothesis is that corrections inside the recurrent computation recover teacher decisions better than an equally sized readout-only update. The contrasting mechanism is that tying the middle update across uses limits expressivity or makes fitting harder. This is a single checkpoint and short update budget. Latency and peak memory are not measured here.

```bash
for seed in 3001 3002 3003 3004 3005; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_update_placement \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
    runs/gpt2-update-placement-new "$seed"
done
python -m ard6.verify_gpt2_update_placement \
  runs/gpt2-update-placement-new evidence/p7-gpt2-ranked-readout
```
