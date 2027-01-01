# Phase 6l

Test per-iteration learned biases inside the shared affine map. Matrix W remains shared across three nonlinear recurrent updates, and the same loop indexes bias vectors bᵢ. The computation is hᵢ₊₁ = hᵢ + 0.25 ReLU(Whᵢ+bᵢ). All arms use 128 hidden units and the same number of dense MACs and serial affine stages. Indexing incurs runtime overhead measured in the benchmark. Three vectors replace a single vector, adding 256 deployed coefficients. The disabled original bias is omitted from deployment. This specifically relaxes full affine weight sharing while retaining a shared matrix.

Cross random versus teacher-mean initialization with shared versus step-specific bias on Digits seeds 1201–1205. The three per-step biases start identical to the corresponding shared bias. Training inputs, optimizer, teacher queries, epochs and validation selection are shared. The hypothesis is that small changes in activation thresholds across iterations improve fidelity. The alternative is that loss of layer-specific linear directions dominates and bias conditioning yields little benefit. The five splits overlap previously used samples. Require the same all-batch gates before advancing.

## Results

The 100 CPU configurations compare five seeds, five models and four batch sizes. Shared-bias students averaged 98.71% agreement from random initialization and 99.07% from teacher-mean initialization. Step-specific biases averaged 98.76% and 99.29%, respectively. The combined approach passed all batches on four seeds, versus one for random/shared bias and two each for the other arms. On batch 128 the combined condition had a mean paired speedup of 3.21×. Seed 1204 missed the agreement gate at 98.44%, although accuracy exceeded its teacher by 0.22 pp.

The combined approach improved agreement against random/shared bias by 0.58 pp (descriptive 95% interval +0.16 to +1.00). At fixed mean initialization the bias modification improved mean agreement by 0.22 pp (−0.17 to +0.61). Thus the combined change improved over the control in these splits, while the independent contribution of bias specialization remains uncertain. The test verifies three calls with the identical matrix and the intended bias slices. No condition passed every seed.

[Raw outputs, metrics and gates](../evidence/p6l).
