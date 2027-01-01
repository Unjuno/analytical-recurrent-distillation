# Phase 6h

Test whether state matching improves three-step recurrent distillation at a fixed inference budget. Hold translation, teacher queries, architecture, training updates and validation selection fixed across conditions. On the retained translation, compare logit-only distillation, final state matching and trajectory matching. For the latter, pair student steps 1, 2 and 3 to teacher steps 3, 5 and 8, respectively. Pool the normalized mean-square errors with equal weights. For final matching, use only the last pair. Each error divides mean-square difference by the mean-square teacher activation, floored at 1e−6. Add the state penalty with unit coefficient to the existing output objective. All arms collect the same state tensors and compute the error during training. No state collection is required by the inference path.

The hypothesis is that teacher state supervision constrains the recurrent map to a better solution. An alternative is that the shared map and trainable encoder and readout can represent the same decisions in another coordinate system. In that case direct state matching may lower MSE without improving decisions. Apply the original paired Dense gates on Digits seeds 801–805. Partitions reuse the finite Digits corpus across seeds.

## Results

Across 80 CPU configurations, logit-only, final-state and trajectory students averaged 98.89%, 99.07% and 99.07% teacher agreement. Both state objectives improved mean paired agreement by 0.18 pp. Descriptive 95% t intervals were −0.59 to +0.94 for final-state matching and −0.54 to +0.89 for trajectory matching. The final-state MSE means were 2.780, 1.013 and 1.838, respectively. Mean teacher-to-student KL fell from 0.00941 nats to 0.00792 and 0.00557. The state metric describes coordinate-level error and need not track discrimination.

The all-batch joint criteria passed in 2/5, 3/5 and 4/5 seeds. Seed 802 failed for every condition. Trajectory matching on that seed achieved 97.78% agreement and lost 0.67 pp of accuracy. The study provides evidence of more passing splits under trajectory matching, with uncertainty about the magnitude and reliability of the fidelity gain. The Dense gate is still open.

[Measurements and gates](../evidence/p6h).
