# Research instructions

## Objective and scope

Compress the computation of a trained deep neural network into shared recurrent state transformations, not merely its storage. Explore adaptive residual gains, projection, operator composition, predictive routing and cost-aware execution. Maintain the same experimental question across implementation changes.

## Invariants

- Preserve recurrence in all proposed student deployment configurations. Shared weights may be invoked multiple times. A one-call pilot, a skip-only or full fusion path may be a clearly labeled diagnostic, never the sole test of ARD.
- Keep ordinary recurrent execution available for nonlinear or uncertain cases. Accelerate predictable segments with a justified approximation or exact algebraic composition.
- Keep the teacher out of the student's timed inference path. Oracle diagnostics are offline and must be labeled.
- Treat teacher agreement and ground-truth accuracy separately. Report distribution fidelity when appropriate. Greedy Top-1 agreement alone does not establish autoregressive equivalence.
- Ensure train/validation/test isolation, fit projection and routing on training data, choose hyperparameters and thresholds on validation. If prior exploratory results informed a design, report that and use a fresh confirmation split.
- Keep original evidence in the historical experiment folders. New measurements go in new run directories with a configuration, reproducible commands, versions, seeds, metrics and errors.
- Do not fabricate experiments, counts, plots, performance or novelty. Distinguish analytical proof, empirical result, hypothesis and uncertainty. Record failed trials, including inadequate teachers or noncomparable baselines.
- Do not overwrite earlier results or remove failed trials merely to simplify the story.

## Experiment and reporting

- Use five seeds by default and paired comparisons. Start with the same teachers and data when testing routing changes; also use matched fit procedures and simple shallow/skip baselines to isolate causal contributions.
- Report Top-1 agreement, ground-truth accuracy, Top-k/KL when meaningful, loop calls, sequential depth, MAC/FLOP estimates, trainable parameters, deployed storage, peak memory (definition), latency and throughput. Include router, grouping, gathering, and merging overhead. Separate offline fit/composition cost and report amortization.
- Record HW, clock information, dtype, backend, threading, batches (1, 8, 32, 128 by default), warmups, measurement samples, median/range and uncertainty. Avoid comparing different APIs or timing with another training job running.
- Initial research targets are >=99% teacher Top-1, <=0.5 percentage-point accuracy loss, >=50% fewer sequential transformations, and both time and deployed bytes saved. These are evaluation goals, not preconditions that block reporting. Explore thresholds on validation and report unmet targets.
- For new experiments, record H (falsifiable hypothesis), T (test and minimum sample), D (decision rule), C (counterhypothesis), U (uncertainty). Report equation dimensions and proof assumptions.
- Use tests for analytical composition, recurrent invocation counts, routing equivalence, data split integrity and raw-output/metric consistency.
- Update the research log and reproducibility instructions when writing new results. Preserve practical failure cases for Codex Cloud.

## Next task

See docs/ROADMAP.md. First establish fair Phase 6 output-directed route learning and cost-aware composition on the same three nonlinear tasks. Use fixed, dynamic, predicted, and composition variants with common projections and operators as controlled ablations. If these remain inaccurate, investigate more expressive but efficiently composable operators and stronger training or routing, and report results. Follow the user's subsequent research direction about Transformer experiments. No GPU access is assumed.

Run Phase 6 from the checkout root with a fresh output directory. Keep paired seed-level data alongside summaries. Record the denominator for depth comparisons.
