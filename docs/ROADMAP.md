# Roadmap and next Codex Cloud tasks

The [Phase 6n Dense confirmation](PHASE6N.md) passed the paired gates on five fresh Digits splits. The staged extension then ran [FFN](PHASE7_FFN.md), [causal Attention](PHASE7_ATTENTION.md) and [GPT-2 Small](PHASE7_GPT2_DISTILL.md) experiments. GPT-2 remains the open fidelity milestone. Its six-call students can reduce block depth and KV occupancy, but held-out teacher decisions and free generation are still far below the target. [GPT-2 resource measurements](PHASE7_GPT2_INPUT_MODULATION.md#cpu-resource-results).

The historical [paired Phase 6 study](PHASE6.md) failed its combined target. The checklist below records the wider research agenda and remaining variants. [Research chronology](RESEARCH_LOG.md).

## Phase 6: output-directed routing and dictionary compression

1. Run the archive audit and verify the Phase 4/5 checkpoints. Record the environment. Preserve old results so new timing records do not silently replace historical ones.
2. Use the same three tasks and teacher models for paired exploratory comparisons. Add independent holdout seeds/splits for confirmation. Improve the nonlinear benchmark if a teacher fails to learn it.
3. Establish matched baselines with the same rank, affine operators, training data and output head: fixed route, dynamic feedback, predicted route, predicted route with two-operator composition. Include the uncomposed loop and a fused diagnostic. Compare simple shallow and skip baselines where informative.
4. Learn routes directly from teacher final-logit/Top-1 targets, optionally with ground-truth CE and intermediate-state loss. Compare hard discrete selection, differentiable soft routing and distillation of a cheap categorical policy. Keep at least two actual shared recurrent updates for proposed deployments. Do not hide training cost.
5. Evaluate a cost objective or constrained validation selection for routing computation, number of distinct routes per batch, deployed parameters, activation memory and latency. Do not claim that a FLOP proxy predicts speed without measurements.
6. Evaluate selective pair precomputation, learned compact pair dictionaries, low-rank factors and/or direct pair predictors. Uncached pairs must have an explicit fallback. Report dictionary coverage and misses, memory, routing overhead and approximation error. Compare grouped batching with vectorized/fused alternatives.
7. For difficult inputs allow adaptive gain, smaller strides or additional nonlinear recurrent iterations. Calibrate fallback and early-exit thresholds using validation only. A teacher-assisted oracle may bound potential but must be excluded from deployment latency.
8. Report paired per-seed results and negative results, including comparison with the original teacher and with the uncomposed version of the same route. The target is teacher Top-1 >=99%, accuracy loss <=0.5 pp, 50% shorter sequential path, and measured latency plus stored bytes reduced. If unmet, document what failed and why.

## Follow-on research

- Evaluate stronger nonlinear benchmarks and real-data classifiers, vary latent rank, operator count, and depth. Try adaptive input-dependent transition bases and shared nonlinear blocks, while keeping recurrence.
- Investigate analytical solutions in useful representations, parallel scans where composition remains compact, and input-dependent cancellation of circuit effects.
- Continue the GPT-2 fidelity investigation at fixed six-call depth. Separate teacher-forced decisions, free generation and internal cache equivalence. Use the next matched experiment in the research log and report behavior on independent splits before any deployment claim.
- Benchmark GPU only if available, including routing and synchronization overhead. Latency, memory and FLOPs are separate metrics.
- Survey prior work on distillation, weight sharing, equilibrium models, state-space/Koopman methods, dynamic depth, conditional computation, and parallel composition before novelty claims. Draft a paper with reproducible tables, limits, and ablations.
