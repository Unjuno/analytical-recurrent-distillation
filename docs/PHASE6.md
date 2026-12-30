# Output-directed recurrent distillation on three nonlinear tasks

## Abstract

Composing adjacent predicted affine steps preserved all tested sequence decisions. On two spirals, learning routes against the teacher's final decision improved mean agreement, but a 9.80 percentage-point accuracy gap remained even with the cost penalty. No student met the combined deployment criteria.

## Protocol

**H** A learned route with frequent-pair reuse can preserve decisions while cutting depth and latency. **T** We paired five seeds 101–105 on Digits, noisy concentric shells and two spirals. Each seed uses the Phase 5 generator and a stratified 20% validation holdout from its training pool. Train/validation/test sizes are 1077/270/450 and 6553/1639/8192 respectively. Digits uses fresh partitions of a previously studied dataset. The historical pilots informed the architecture. No new independent population was collected.

Each teacher has an input map, four untied residual blocks and an output map. Students reuse the frozen encoder, projected head and training-only basis. Loop and KD train the same shared ReLU block with labels or a 20/80 label/teacher blend. Both inherit teacher features. Single uses one affine map. Fixed and dynamic select from a common four-map bank once or at each step. Sequence regresses the four dynamic decisions from the initial state. Compose stores all 16 pairs. Rank approximates their residuals. Dict caches four training-frequency pairs with exact fallback. Output learns final decisions. Cost adds the miss penalty and deploys the sparse cache. Gain chooses 1, 0.75 or 1.25 by validation agreement per initial cluster. Only fixed or forecast segments are collapsed. See [derivation](THEORY.md).

**D** Each paired comparison requires agreement ≥99%, accuracy loss ≤0.5 pp, at least 50% fewer sequential affine transformations, lower median time and lower estimated peak and serialized bytes. Teacher depth is six. The student includes encoder, projection, head, routing maps and sequential state maps. Dictionary depth is the worst-case executed schedule including speculation. Even two state calls require at least five transformations in this design. This structural limitation rules out the depth target in advance.

## Results

Five-seed means for full predicted composition. Speed is the mean paired teacher/student latency ratio at batch 128.

| Task | Teacher accuracy | Student accuracy | Agreement | Loss (pp) | Speed |
|---|---:|---:|---:|---:|---:|
| Digits | 97.2% | 96.7% | 98.62% | 0.58 | 0.66× |
| Shell | 100.0% | 99.7% | 99.71% | 0.25 | 0.73× |
| Spiral | 98.8% | 83.5% | 83.95% | 15.22 | 0.71× |

![Paired CPU speed by batch](../evidence/p6/speed.png)

On Digits at batch one, composition reduced mean estimated peak from 304168 to 125048 bytes versus the teacher, while latency rose from 35.25 to 48.19 µs. Against sequence at batch 128, mean pair construction took about 92 µs and saved 425 µs per batch, recovering the incremental cost within one batch. There is no corresponding break-even versus the faster teacher at that batch. Rank eight reduced Digits agreement to 60.4%. On spiral, sequence, output and cost reached 83.95%, about 86.9% and 89.51% agreement. The cost variant averaged 3.33 calls against 2.43 for the sequence dictionary. These routes differ, so this comparison cannot isolate the penalty's effect.

## Measurement and uncertainty

[Summary CSV](../evidence/p6/summary.csv) gives means, medians, extrema and descriptive 95% Student t intervals (4 df) over seeds. **U** Splits overlap across seeds, intervals are unadjusted and can cross natural bounds. Per-seed JSON preserves all 31 wall times after 10 warmups on the first test batch of each size. Throughput is batch divided by median seconds. Timing includes gathers and merging. Router time separately instruments decisions and miss detection over 11 runs, excluding bank gathers. Fixed ordering and hot inputs can bias timings. CPU only, no CUDA device available.

MACs per example cover dense products including routers and speculative work. FLOPs use twice MACs, excluding nonlinearities, indexing and bias. Peak is tensor storage for model plus dispatch-observed live temporary tensors excluding input, allocator overhead and backend workspace. It is an estimate, not process RSS. Params counts floating coefficients. File bytes use independent torch serialization. Stage seconds are incremental in build order. In particular fixed fits the common bank, sequence fits the predictor and compose builds the table before dict selects entries. Dynamic reuses fixed. Model training times include setup. Test calls average over the full split, calls over the timed batch. Top-k compares unordered sets with k=3 on Digits and trivially k=2 on binary tasks. KL is teacher to student in nats. MSE compares final projected hidden states. NPZ stores labels, logits and per-item MSE.

## Failure analysis and next experiment

**C** Routing traffic may dominate small matrix products. Alternatively the bottleneck may be the loss of nonlinear information under projection. Identical predicted and composed decisions isolate the observed agreement gap upstream of exact composition. Compare grouped execution at frozen routes and vary projection rank separately. Test deeper teachers with a feasible depth budget and matched cached output-only controls before extending to Transformer FFNs, attention and GPT-2 Small. KV consistency, token dependence and generation drift remain untested.
