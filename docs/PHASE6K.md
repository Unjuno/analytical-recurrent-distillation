# Phase 6k

Replicate average initialization against random initialization on Digits seeds 1101–1105. Cross both initializations with updating or freezing the inherited input and output layers. The frozen arms train only the shared block. All arms have an identical inference graph, match translation batches, teacher queries and training updates, and use held-out validation agreement for checkpoint selection. Report all four paired deployment batch sizes and retain every result. Frozen layers still count toward deployed parameters and storage. Their training backward computation can differ.

The hypothesis is that averaged weights start closer to the teacher and benefit from retaining its input and output maps. The competing hypothesis is that the maps require joint adaptation to compensate for the reduced depth. The arithmetic average may also simply change optimization variance over splits. The five splits reuse the finite corpus, and intervals are descriptive.

## Results

Across 100 CPU measurements, mean agreement was 98.98% for random and trainable endpoints, 99.11% for averaged and trainable endpoints, 99.24% for random and frozen endpoints, and 99.11% for averaged and frozen endpoints. Each arm passed the joint gates at every batch size on two of five seeds. The average-initialized trainable arm did not reproduce its prior four passing seeds.

Freezing with random initialization changed agreement by +0.27 pp versus updating both maps (descriptive 95% interval −0.33 to +0.86). With average initialization the paired difference was 0.00 pp (−0.87 to +0.87). The audit confirmed the frozen maps were bitwise identical to the teacher's corresponding maps in all ten saved frozen students.

Two instances passed the quality gates but failed the latency criterion for one batch. Averaged and trainable seed 1101 measured 0.91× teacher speed at batch 8. Random and frozen seed 1105 measured 0.97× at batch 128. With five seeds and single timing sessions these marginal differences may reflect runtime variation. Accuracy and fidelity also failed in other seeds, so latency variation alone does not explain the overall result.

[Raw measurements and gates](../evidence/p6k).
