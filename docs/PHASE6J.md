# Phase 6j

Compare random initialization of the shared recurrent block, arithmetic averaging of the eight teacher blocks, and ridge initialization from teacher trajectories. The three students use the same translator, architecture, optimizer, updates and output-only distillation. Each teacher is trained on its split from Digits seeds 1001–1005. Validation selects the student by agreement with accuracy as a tie-breaker. Ridge adds one teacher trace pass over the training data and a double-precision linear solve. Its cost is included in the student preparation time. No change to the three-call inference graph is required. Teacher calls within the training loop are matched. All four batch sizes must pass the original paired gates.

For teacher states h₀, h₃, h₅ and h₈, regress 4(hⱼ−hᵢ) on the augmented input [hᵢ,1] for segments (0,3), (3,5) and (5,8). With D the stacked augmented input and R the stacked residual targets, initialize the student matrix and bias from (DᵀD + 0.01I)⁻¹DᵀR. This is an unconstrained least-squares fit to preactivations. Applying the operational ReLU may worsen residual predictions. The arithmetic mean control uses no state information and ignores differences in which directions teacher blocks activate. The causal hypothesis concerns the starting weights. It does not require state alignment at convergence. Split-level descriptive intervals apply only to the studied partition protocol on the finite Digits corpus.

## Results

Initial validation agreement averaged 88.37% for random, 96.15% for average, and 97.93% for ridge initialization. After training, test agreement averaged 98.84%, 99.20% and 98.76%, respectively. Relative to random initialization the paired test differences were +0.36 pp for average (descriptive 95% interval −0.39 to +1.10) and −0.09 pp for ridge (−0.51 to +0.33). The initially best variant did not retain its advantage after output training. Validation and test use different partitions and the two measurements should not be interpreted as a learning curve on one dataset.

Across 80 CPU measurements, the all-batch joint gates passed on two, four and two seeds respectively. Average initialization matched teacher ground-truth accuracy on average. It failed seed 1002 with 98.44% agreement and a 0.67 pp accuracy loss. This does not satisfy the all-seed gate. The variation motivates a confirmation with average initialization selected in advance and a matched random control.

[Measurements, initialization audit and gates](../evidence/p6j).
