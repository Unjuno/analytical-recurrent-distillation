# Phase 6g

Test whether adding original-image ground-truth supervision improves student accuracy without lowering teacher agreement. In each pair of original and translated inputs, retain the same teacher loss on the translation. On the original, replace 0%, 25% or 50% of the distillation loss with hard ground-truth cross-entropy. These coefficients are mixing coefficients on losses with different scales. The translation, teacher calls, input count, initialization and epochs are matched. Evaluate the Phase 6b gates on Digits seeds 701–705. Models still select checkpoints by validation teacher agreement with accuracy as a tie-breaker. The competing hypothesis is that labels and teacher decisions disagree on some original images, generating conflicting optimization signals. Splits share the same finite corpus and overlap across seeds.

## Results

Across 80 CPU measurements, original-image label weights of 0%, 25% and 50% reached mean agreement of 99.11%, 99.16% and 98.98%. The paired differences from pure distillation were +0.04 pp (descriptive 95% interval −0.08 to +0.17) and −0.13 pp (−0.38 to +0.11). Mean accuracy loss was 0.09 pp for 0% and 25% and 0.04 pp for 50%. The all-batch gates passed on 3/5, 3/5 and 2/5 seeds, respectively. None of the weights improved the agreement or accuracy of the two seeds that failed with the control. This experiment does not establish an advantage for label mixing at the tested settings. The report describes realized metrics on the same finite Digits corpus.

[Measurements, logits and seed gates](../evidence/p6g).
