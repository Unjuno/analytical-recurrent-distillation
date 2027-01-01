# GPT-2 end-to-end continuation distillation

Recreate the five trained student pairs from the preceding stage using the same pinned model, WikiText-2 partitions, seeds 1701–1705 and 24 local updates per group. Continue each with a second set of rank-16 factors attached to the already folded projections. For 12 updates at learning rate 0.001 and batch size two, propagate gradients through all six stages and minimize temperature-two output cross-entropy with the teacher. The teacher supplies offline target logits on the original tokens. In contrast to stage-local fitting, the inputs to deeper blocks are the student's actual activations. Select by validation temperature-two KL at steps 0, 4, 8 and 12. Factor corrections are fused back into the original matrices with a numerical equivalence check.

The hypothesis is that local state reconstruction leaves systematic errors after composition that can be reduced by training the whole student on output fidelity. The paired comparison before and after continuation measures the change attributable to the additional procedure. It does not isolate objective from extra optimization, and the untied control has twice as many adapter parameters. The small data budget, overlapping per-seed windows and fixed prompts limit generalization. Report held-out next-token NLL and teacher agreement, full versus cached differences along the same trajectory, and free greedy prefix agreement. The deployment graph does not include adapters or the teacher.

```bash
for seed in 1701 1702 1703 1704 1705; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_e2e \
    runs/gpt2-source runs/wikitext2 runs/gpt2-e2e-new "$seed"
done
```

Source files and checksums are in [the local distillation protocol](PHASE7_GPT2_DISTILL.md). Add `--save-weights` for local folded checkpoint files.
