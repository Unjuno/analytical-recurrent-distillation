# Phase 6m

Replicate teacher-mean initialization with per-iteration biases on new Digits seeds 1301–1305. Use the same architecture and training as Phase 6l's combined condition. Compare its output-distillation loss alone with two additional terms. For each example take the teacher's two highest-scoring class indices and compute the student and teacher logit differences on that ordered pair. The matching arm adds 0.25 times the smooth L1 error between the two differences. The hinge arm adds 0.25 times the positive part of the teacher difference capped at one minus the student difference. The cap calibrates the target in logit units. Both objectives apply to original and translated inputs. Teacher queries, update count and deployment graph are matched.

The hypothesis is that direct supervision of the top two classes improves order preservation. A competing hypothesis is that the relevant rival is often a class outside the teacher's top two. This term may also trade label accuracy against agreement on teacher errors. Require the same all-batch deployment gates. The corpus is finite and split overlap limits confidence interval interpretation.

## Results

Across 80 CPU measurements, the replication control averaged 99.42% teacher agreement and passed every batch gate on three of five seeds. Margin matching and hinge each averaged 99.33%, a paired change of −0.09 pp. The descriptive 95% intervals were −0.40 to +0.23 pp and −0.51 to +0.33 pp respectively. Margin matching passed four seeds and hinge three. Both lost mean agreement relative to control, despite passing the deployment gates for seed 1304, where the control's latency failed one gate. The count improvement thus does not establish a fidelity improvement. Seed 1303 failed agreement for all three conditions.

The held-out error audit found the control chose the teacher's runner-up in all 13 disagreements. Matching chose the runner-up in all 15 and hinge in 14 of 15. Thus the observed errors mostly involved exactly the pair the losses target, but the extra supervision did not reduce their number. Counts across seeds can contain repeated images. Fixing a particular score gap is insufficient evidence of improved generalization near decisions.

[Measurements and error audit](../evidence/p6m).
