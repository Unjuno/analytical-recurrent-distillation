# Phase 6i

Replicate Phase 6h trajectory matching against the output-only control on Digits seeds 901–905. Compare a new alternative that linearly decays the trajectory coefficient from one at epoch zero to zero at epoch 30 and then optimizes only the output objective. Use the same teacher, translated inputs, student initialization, teacher queries, checkpoint selection and 60 training epochs. Both state variants match student stages 1, 2 and 3 against teacher stages 3, 5 and 8. Compare all resource gates over batches 1, 8, 32 and 128 with the original Dense thresholds.

State supervision may be most helpful while the student organizes intermediate representations. Continued state matching may compete with the final decision loss. The alternative is that its regularization needs to persist late in training. Checkpoint selection uses validation teacher agreement, so selected checkpoints can precede the end of coefficient decay. The five fresh partitions overlap earlier splits through the finite Digits dataset. Tests use seed-level paired differences and descriptive intervals.

## Results

The 80 CPU measurements covered five seeds, four models and four batch sizes. Output-only control averaged 99.16% agreement, constant trajectory supervision 98.93%, and decayed trajectory supervision 99.20%. Constant supervision changed paired agreement by −0.22 pp (descriptive 95% t interval −0.42 to −0.03), and decay by +0.04 pp (−0.41 to +0.50). All four batch sizes passed the joint gates in 2/5, 2/5 and 3/5 seeds respectively. The constant trajectory approach did not reproduce its earlier four passing seeds.

Validation selected decay checkpoints at epochs 12, 52, 31, 13 and 17, counting from one. Only two checkpoints were selected after the coefficient reached zero. Consequently this study evaluates the schedule with validation checkpoint selection. It gives limited evidence about the performance of a completed output-only refinement period. Both remaining failures of decay exceeded the accuracy-loss threshold, and seed 904 also failed agreement. None of the methods passed the Dense gate.

[Measurements, raw predictions and gates](../evidence/p6i).
