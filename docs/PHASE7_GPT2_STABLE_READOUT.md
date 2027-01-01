# Smaller output-loss updates and validation KL guarding

The [output readout experiment](PHASE7_GPT2_OUTPUT_READOUT.md) found that the original learning rate sometimes selected a one-token validation Top-1 gain with worse KL. Refit the same affine residual on fresh WikiText-2 split seeds 2801–2805. Start both output-loss trajectories from the same ridge initialization. Keep 12 updates, the same sampled 32-token batches, AdamW without decay and the full teacher-distribution objective. Compare learning rates 0.0003 and 0.00003. Check validation at steps 0, 3, 6, 9 and 12.

For each trajectory, select maximum teacher Top-1, then lower KL and earlier step. On the smaller-rate trajectory also apply a separate rule that rejects checkpoints with validation KL above the unchanged ridge. Both small-rate readouts are selected from exactly the same candidate weights. Keep ridge as a reference. This isolates learning rate using the unconstrained selections and the KL rule using the two small-rate selections. There is no KL-guarded arm at the standard rate. If the guard always chooses the original ridge, report that as a fallback. The guard is offline and does not guarantee lower held-out KL.

Each seed samples 64 official training, 12 validation and 24 test windows. Evaluate teacher Top-1, Top-100 inclusion, labeled accuracy, NLL and teacher KL, plus six-token greedy prefix length on 24 WikiText and five existing hand-written prompts. Test the inference hook against direct hidden-space evaluation and compare cached/full decisions. The repeated hand-written prompts vary only across fitted readouts, and intervals across the five splits are descriptive. All conditions keep six calls and one vocabulary projection. Inference time and peak memory are not remeasured.

```bash
for seed in 2801 2802 2803 2804 2805; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_stable_readout \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
    runs/gpt2-stable-readout-new "$seed"
done
python -m ard6.verify_gpt2_stable_readout \
  runs/gpt2-stable-readout-new evidence/p7-gpt2-output-readout
```
