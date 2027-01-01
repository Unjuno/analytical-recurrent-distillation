# Phase 6n

On Digits seeds 1401–1405 compare a frozen trained recurrent model against two affine readout corrections. The shared matrix, per-iteration biases, encoder and training are identical across arms. For residual e = teacher_logits − student_logits, use ridge regression on either student logits or final hidden states, augmented with a constant. Fit on training inputs only. Use penalty 0.01, 0.1 or 1 and scale 0, 0.25, 0.5 or 1. Select by validation agreement, then accuracy, then smaller scale. The scale-zero model is the original readout. Report every held-out comparison, including no-op selections. Calibration adds offline teacher calls and linear solves and the reported calibration seconds are additional to student training.

If logits are W h + b and the correction is A logits + a, the fused readout is (W + s A W)h + (b + s(Ab+a)). For hidden corrections it is (W+s A)h + (b+s a). Thus neither variant adds a deployed kernel, stage or parameter. The hypothesis is that residual logit discrepancies have a stable affine component. The alternative is that the errors are local to nonlinear boundaries or that training residuals do not transfer. Require the original all-batch gates. The split-level intervals are descriptive because the finite Digits corpus is reused.

## Results and stage decision

Across 80 CPU measurements, the uncalibrated recurrent control passed every predeclared gate in all five fresh seeds and all four batch sizes. Top-1 agreement averaged 99.64%, with a minimum of 99.33%. The maximum accuracy loss was 0.44 pp. Both calibrated variants also passed all seeds, but neither changed agreement. Validation selected zero correction in nine of ten trials. The one nonzero correction, logits on seed 1404, left agreement unchanged and reduced accuracy by 0.22 pp. The simpler control is the candidate supported by these measurements.

The candidate uses a common recurrent matrix and three separate bias vectors. It therefore preserves matrix sharing while relaxing complete affine parameter sharing. The observed pass applies to this fixed configuration on these five Digits splits. Earlier splits had failures and this is not a population guarantee. This observed confirmation, together with the previously reported synthetic-task results, supports opening the staged Transformer FFN experiment. Attention and GPT-2 Small require separate evidence.

[Measurements, validation choices and gates](../evidence/p6n).
