# Phase 6e

Compare uniform sampling, five-step bisection, and a 50/50 mixture on Digits seeds 501–505. The mixture alternates each training example between sampling procedures by epoch and training index parity. The procedure uses three calls to the same 128-wide recurrent block at inference. All students use the same teacher, initialization, optimizer, source examples, updates and number of queried and retained segment points. Each query uses the teacher logits from the selected midpoint or draw. The training budget counts queries and updates, and does not hold wall time constant. Apply the Phase 6b gates per seed and batch.

The hypothesis is that coverage of the segment and proximity to the teacher boundary offer complementary supervision. The alternative is that both approaches introduce examples away from the population of original digit images. Test splits overlap across seeds because the corpus is finite. Comparisons use paired seed-level agreement differences.

## Results

Measured 80 CPU configurations. Mean agreement was 98.89% for uniform sampling, 98.49% for bisection, and 99.02% for the mixture. The mixture passed all gates at every batch size for two of five seeds, matching uniform sampling. Bisection passed one. The mixture's paired effect versus uniform sampling was +0.13 pp (descriptive 95% interval −0.24 to +0.50). Versus bisection it was +0.53 pp (−1.22 to +2.28). The intervals allow improvement and deterioration. The mixture's worst agreement was 98.00%, and it exceeded the accuracy-loss limit on three seeds.

This leaves the Dense fidelity gate open. A separate hypothesis is that supervised examples closer to the original digit distribution, such as training-only local perturbations, can preserve accuracy and agreement more reliably than cross-class segment sampling.

[All measurements](../evidence/p6e) include retained logits, validation histories, timing data and per-seed gates.
