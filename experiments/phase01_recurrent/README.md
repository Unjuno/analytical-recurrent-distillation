# Analytical Recurrent Distillation — Phase 1
Reproduce with Python, NumPy 2.3.5, PyTorch 2.16.0+cpu (FP32 default, PWL fit float64 then FP32 inference).
Run in order:
  python run.py > progress.log
  python run_staged.py > staged.log
  python symbolic.py
  python audit.py
  python summarize.py
  python oracle.py

Data: 5 seeds 0–4; 4096 training / 2048 validation / 8192 test per seed/task.
XOR uses distinct 16-bit patterns within seed; splits can overlap across seeds.
Tent uses uniform random float32 inputs. Teacher is analytically constructed, not trained: repeated dense ReLU transition (4 or 8 steps), independent identical weights copied for dense teacher accounting. Ground truth verified independently for every input.
Student: width-32 shared residual ReLU transition, fixed scalar readout 8*(2*h[0]-1). No input encoder; both labels and supervised-state variants share task-specific dimensions. Plain trained against labels, KD adds teacher states and soft output. Gain uses positive scalar 2*k*sigmoid(linear(state,stride)), only on jumps. Compose uses stride-conditioned shared neural block and directly distills jumps. First run simultaneous objectives; staged run trains state MSE first and final loss at epoch 85+, adds jump supervision after epoch 50. 100 epochs, Adam, 256 minibatch, .003 learning rate then .0005 at epoch 70. Staged analysis is exploratory (same seeds/data as pilot).
Adaptive: learned linear predictor of log max absolute jump error fitted on train trajectories, validation threshold selected to minimize mean calls with <=1 percentage point decline relative to own stride-1 model. First call ordinary, at least 2 actual calls per sample. For fixed stride and symbolically composed methods use equal strides, >=2 passes. No teacher execution in student inference.
Symbolic fits assume known operator families GF(2) linear for XOR and scalar PWL for tent. No hand-coded coefficient or knot supplied to those fits. GF(2) rank checked; tent estimates slopes in 128 bins then line intersections. Power construction offline via squaring/composition. Not an automatic family discovery method. Manual shortcut explicitly given parity formula or tent fractional-part formula. No measured multi-core parallel speedup.
Artifacts:
results.csv and staged.csv are training-run measurements (timing affected by simultaneous runs; teacher stores trajectory).
audited.csv is authoritative final evaluation: sequential timing without other training, teacher final-only, deterministic router refit (thresholds may differ from earlier runs). test_predictions.npz contains every audited binary prediction and independent ground truth. summary.txt verifies predictions and aggregates 5 seeds. symbolic.csv has exploratory learned operator compile timings. oracle.txt gives ideal nonnegative scalar teacher-state reachability diagnostics, not accuracy. Model weights and routers included. All models evaluated without gradients.
MAC counts include dense matrix multiplications including gate and router. Scalar ops are estimates for bias, ReLU, addition, sigmoid as one primitive, modular arithmetic, search comparisons, etc. They omit memory/dispatch/indexing, explicit scalar op implementations may have different hardware costs. Approx total arithmetic primitive count 2*MAC+scalar_ops treating a MAC as 2 (not hardware FLOPs; mod/sigmoid/search are distinct operations). Manual constants not counted as learned parameters. GF2 and PWL count stored operator coefficients/knots, not training-only artifacts. PWL search estimates use a conservative ceil(log2(regions)+1) per call. Timing CPU AMD EPYC 9V74 nominal observed /proc/cpuinfo ~2.596 GHz, 1 torch thread, 5 warmups and 21 perf_counter_ns observations at batch 1/128, per-call median; includes Python dispatch but excludes training, offline compilation and shared fixed output readout. No guarantee of GPU speedup.
