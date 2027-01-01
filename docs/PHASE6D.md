# Phase 6d

Compare distillation at a bisected teacher decision boundary and uniform points on the same nearest cross-class segments. Digits split seeds 401–405 are held out from earlier split selection. Both models use three calls to a 128-wide shared block, the same initialization, and five teacher evaluations per training segment per update. The uniform control trains on its fifth draw. Bisection keeps one endpoint with the source teacher class and one endpoint with a different class. Each visit uses the fifth midpoint for distillation. Multiple crossings are possible and the procedure gives no guarantee of locating the nearest boundary. Models also train on each segment's original source with cached logits. The teacher and gates follow Phase 6b.

The hypothesis is that placing samples closer to the teacher's actual class transition improves test agreement under the same teacher evaluation budget. The alternative is that repeated sampling of a nearly fixed point reduces coverage and that pixel-space segments poorly approximate the test distribution. The comparison changes both placement and diversity.

## Results

All five teachers passed the 95% accuracy floor. Across 60 CPU measurements, uniform segment sampling averaged 99.38% teacher agreement, with a worst seed of 98.67%. Bisection averaged 99.24%, with a worst seed of 98.89%. The paired difference was −0.13 pp, with a descriptive 95% t interval of −0.63 to +0.37 pp. At batch 128 the combined gates passed in three seeds for uniform sampling and two for bisection. Both failed the all-seed requirement. The teacher, labels, and test inputs were paired within seed. Splits reuse images across seeds.

The independent training-input audit verified opposite-class bracket endpoints after every iteration. Median teacher margins were 0.21–0.24 with bisection and 3.20–3.94 with uniform sampling. Sampling close to the class transition alone did not produce a reliable gain. A follow-up can vary the mixture of uniform and bisected points at fixed query budget, or compare nearest-neighbor augmentation with additional original-domain examples. Transformer evaluation remains contingent on the Dense gates.

[Raw outputs and measurements](../evidence/p6d) include validation histories, logits, CPU timing samples, training seconds and summaries.
