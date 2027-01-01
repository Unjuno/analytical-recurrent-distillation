# Phase 6f

Test whether preserving the local structure of training images improves agreement and ground-truth accuracy. Compare a uniform draw along a nearest cross-class segment to clipped additive Gaussian pixel noise with standard deviation 0.12 and a bilinear translation of at most half a pixel per axis with zero padding. All pictures are scaled to [0,1]. Each condition uses five teacher queries and retains the fifth point, with the same update count and architecture. The student uses three shared recurrent calls. The teacher, score-based checkpoint selection and gates follow Phase 6b. Seeds 601–605 form new splits of the same finite corpus. Splits overlap across seeds. Subsequent interpretation should distinguish teacher fidelity from accuracy on labels.

## Results

Across 80 CPU configurations, mean teacher agreement was 99.02% for segment sampling, 99.20% for pixel noise, and 99.24% for translations. Pixel noise improved paired agreement by 0.18 pp (descriptive 95% interval −0.18 to +0.54) and translations by 0.22 pp (−0.05 to +0.50). Both local conditions passed every gate across four batch sizes on three of five seeds, compared with two for the control. The translations averaged 96.53% accuracy versus 96.89% for the teacher and 96.49% for segment sampling. Seeds 601 and 603 exceeded the permitted accuracy loss for both local variants. At batch 128 translation averaged 2.79× paired CPU speedup.

The observed improvements are compatible with a small advantage for local perturbations, but also with split variation. The variants were selected before test evaluation. The two reported intervals are descriptive and unadjusted. No variant met the full Dense prerequisite. The remaining failures motivate testing whether a small ground-truth term in the distillation loss improves accuracy while preserving teacher agreement.

[All measurements and per-seed gates](../evidence/p6f).
