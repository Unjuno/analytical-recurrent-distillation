# GPT-2 terminal suffix sensitivity

The [boundary ablation](PHASE7_GPT2_LATEST_BOUNDARY.md) found reduced late state error with little change in teacher Top-1. Test whether the final anchored GPT-2 block and tied readout respond more strongly to residual error along a decision margin than to an equally large orthogonal perturbation. Use the frozen six-call anchor from the earlier study, five fresh window samples (3801–3805) and 24 test windows per sample. These samples vary evaluation inputs for one checkpoint. No new model is fit.

For the last token in each 16-token prefix, hold fixed the teacher winner and the best student competitor other than that winner. Let (m(h)) be their logit difference when the student suffix consumes (hinmathbb{R}^{16	imes768}). Fix the pair at the original teacher and student logits. Evaluate the full gradient of this scalar through the suffix, including its dependence on previous positions. With (d=h_t-h_s), (u=
abla m(h_s)/|
abla m(h_s)|_2), and (a=u^	op d), decompose (d=au+v).

Compare the gradient component (au) with (|a|v/|v|_2), which has the same norm. A second control moves along (v) by (|v|_2-sqrt{|v|_2^2-a^2}) when feasible, matching the reduction in squared state error. Both controls point toward the teacher along the chosen component. Report what fraction of state error lies in the gradient component, how the two directions change the pairwise margin, and the actual full-vocabulary Top-1 changes. A linear approximation predicts the first-order margin change (
abla m(h_s)^	op d) under the full state swap. Report its correlation with the measured change. The anchored suffix consumes the teacher state only in these Oracle interventions.

The primary comparison is the mean fixed-pair margin increase from the gradient component minus the equal-norm control, restricted to tokens where the frozen student disagrees with the teacher. A positive lower endpoint of the paired 95% t interval across five sets supports the directional hypothesis on this anchor. Real Top-1 recovery is secondary because unseen rivals can overtake the original pair. Smoothness only guarantees the gradient approximation locally. Full state replacement is an offline check that quantifies how much of the observed gap is upstream of the suffix. Forward replay must match the original student logits before intervention. No deployment timing, generation, cache or GPU benchmark is performed.

```bash
for seed in 3801 3802 3803 3804 3805; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_suffix_sensitivity \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
    runs/gpt2-suffix-sensitivity-new "$seed"
done
python -m ard6.verify_gpt2_suffix_sensitivity runs/gpt2-suffix-sensitivity-new evidence
```

## Error check

By construction the equal-norm control has zero first-order effect on this fixed pair, and the gradient component has first-order effect (a|
abla m(h_s)|_2). That identity alone gives no evidence about finite perturbations or vocabulary-wide ranks. The primary outcome evaluates the exact nonlinear suffix. The pair depends on the original teacher and student outputs, so recovery rates are specific to these Oracle directions. They cannot be read as attainable rates for a learned correction.

## Results

Five CPU runs covered 120 distinct test windows. The overlap check found no matching windows across the five samples or with the three prior trajectory studies. Linux on AMD EPYC 9V74, Python 3.12.14, PyTorch 2.16.0+cpu, Transformers 4.57.6, eager attention and float32 were used. Each process used one PyTorch, OMP and MKL thread. CPU frequency was unavailable through cpufreq. CUDA was unavailable.

| Intervention | Teacher Top-1 | Initially wrong decisions recovered | Mean fixed-pair margin gain on initial misses |
|---|---:|---:|---:|
| Original student | 34/120 | 0/86 | 0 |
| Equal-norm orthogonal | 34/120 | 0/86 | +0.0025 |
| Equal-state-error reduction | 34/120 | 0/86 | approximately 0 |
| Gradient component | 103/120 | 72/86 | +9.33 |
| Full state swap | 120/120 | 86/86 | +6.59 |

The gradient component increased the fixed-pair margin by 9.33 logits relative to the equal-norm control [7.87, 10.79], using a paired 95% t interval over the five sets. The equal-state-error control was feasible on every initial miss. The gradient component represented 0.032% of mean squared state error on those positions and changed three initially correct decisions into errors. The mean within-set correlation with measured full-swap margin change was 0.845 for the linear directional estimate and −0.028 for the raw state MSE. The full swap reproduced the teacher pair margin at every recorded position. The gradient component can exceed the teacher's own margin because it overcorrects one chosen direction and the remaining residual contributes differently.

This diagnostic localizes next-token sensitivity in one anchored suffix. It uses the teacher winner and the teacher state to choose the correction and measures one position per teacher-forced window. Its recovery rates cannot be interpreted as deployment results. A follow-up can use frozen-anchor gradients on training windows only to supervise their corresponding state-error projections, then compare with a matched unweighted state loss on a new held-out split. The competing hypothesis is that directions anchored to particular training decisions have too little shared structure to generalize.

[Raw JSON, CSV and figure](../evidence/p7-gpt2-suffix-sensitivity).

![Paired margin changes and recovered decisions](../evidence/p7-gpt2-suffix-sensitivity/suffix.png)
