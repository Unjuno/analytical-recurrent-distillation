# Phase 6b protocol

H. A trained shared nonlinear block can match an eight-block untied teacher with three calls, without router traffic. C. A shallow untied KD network can explain any speed or fidelity improvement. T. Seeds 201–205 on each Phase 6 task, batches 1/8/32/128. Compare a shallow untied KD control, shared labels, shared KD and shared KD with training-input interpolation. Freeze design before inspecting test predictions. Select teacher by validation accuracy and students by validation agreement, breaking ties by accuracy.

D. Require at least 95% teacher accuracy per seed, 99% Top-1 agreement, at most 0.5 pp accuracy loss, depth at most half, lower latency, peak and serialized bytes on each paired case. Require every seed and batch for a task-level pass. U. Five splits overlap on Digits and are insufficient to establish population equivalence. A deeper teacher changes the denominator. No claim of acceleration against the earlier six-stage teacher.

## Method

For input dimension d and class count c, initialize h₀ = ReLU(Ax+a) with A of shape 128 by d. Iterate hᵢ₊₁ = hᵢ + 0.25 ReLU(Bᵢhᵢ+bᵢ) with 128 by 128 matrices, then apply a c by 128 readout. Teacher and shallow control have eight and three independent blocks respectively. The recurrent models use one B and one b three times. For r calls, sequential affine depth is 2+r and dense MACs per example are 128(d+c)+16384r. Sharing saves two sets of 16512 coefficients relative to shallow at equal MACs. No segment is analytically merged across unknown ReLU masks. Router and composition costs are zero by construction.

All students initialize input and output layers from the teacher and update them. Labels trains on ground truth but still uses teacher initialization and validation agreement. Shallow, distill and mix use 4 CE(L/2,softmax(T/2)) + 0.25 CE(L,argmax T) where L and T are student and teacher logits. Mix doubles each training batch with convex combinations of neighboring shuffled inputs at uniform mixing weights in [0,0.5). Teacher queries for those points occur only during training. AdamW with cosine annealing starts at 0.003 for 60 epochs (30 for shell). Batch sizes are 128 for Digits and 512 otherwise.

Measurement follows [Phase 6](PHASE6.md) with final hidden MSE in the common 128 coordinates. Hidden representations can change basis during fitting. Input batches are fixed and timings include Python overhead. Teacher stage seconds include preparing targets. The paired intervals use five seed-level differences in agreement, not individual examples. They are descriptive and unadjusted for multiple comparisons.

## Results

All 15 teachers exceeded 95% held-out accuracy. The recurrent mix variant reached the following five-seed means. Pass counts require all four batch sizes within a seed.

| Task | Teacher accuracy | Student accuracy | Agreement | Worst agreement | Speed at 128 | Peak reduction at 128 | Passing seeds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Digits | 96.89% | 96.40% | 99.02% | 98.00% | 2.47× | 60.56% | 3/5 |
| Shell | 99.87% | 99.92% | 99.93% | 99.90% | 2.59× | 62.93% | 5/5 |
| Spiral | 98.50% | 98.24% | 99.65% | 99.52% | 2.58× | 63.55% | 5/5 |

![Speed by batch](../evidence/p6b/speed.png)

Both synthetic tasks passed for every method including shallow and labels. Reduced depth alone could explain speed improvements. Weight sharing demonstrably saves coefficients, but the extra effect of KD on agreement relative to labels is +0.36 pp on Digits, +0.032 pp on shell and −0.13 pp on spiral. The [paired differences](../evidence/p6b/paired.csv) include zero in the descriptive 95% interval for Digits and spiral. Mix also uses more training examples per step. No evidence here isolates a benefit from analytical composition.

No method passed all Digits seeds. Shallow passed one, labels and distill passed none. Mix failed seeds 202 and 205 with 9 and 6 disagreements out of 450 and accuracy losses of 1.33 and 0.89 pp. In a post hoc analysis all 22 mix disagreements across splits fell in the lowest fifth of teacher logit margins within each test split. These 22 observations can include repeated images. Margin concentration is consistent with a decision-boundary problem, but small margins also make ordinary perturbations more likely to flip predictions. It does not show that margin-focused training will fix them. Test that intervention using training-only margins and fresh partitions before considering Transformers.

[Full statistics](../evidence/p6b/summary.csv) · [Error counts](../evidence/p6b/margins.csv) · [Environment](../evidence/p6b/environment.json). CPU only. Peak estimates exclude backend workspaces. Agreement gates use observed samples, not confidence bounds. Accuracy and fidelity are evaluated once on the entire test split and repeated in timing rows for convenience.
