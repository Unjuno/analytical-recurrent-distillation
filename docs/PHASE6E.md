# Phase 6e

Compare uniform sampling, five-step bisection, and a 50/50 mixture on Digits seeds 501–505. The mixture alternates each training example between sampling procedures by epoch and training index parity. The procedure uses three calls to the same 128-wide recurrent block at inference. All students use the same teacher, initialization, optimizer, source examples, updates and number of queried and retained segment points. Each query uses the teacher logits from the selected midpoint or draw. The training budget counts queries and updates, and does not hold wall time constant. Apply the Phase 6b gates per seed and batch.

The hypothesis is that coverage of the segment and proximity to the teacher boundary offer complementary supervision. The alternative is that both approaches introduce examples away from the population of original digit images. Test splits overlap across seeds because the corpus is finite. Comparisons use paired seed-level agreement differences.
