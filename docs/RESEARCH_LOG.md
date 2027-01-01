# Research log

## Starting question

Can a mechanistically interpreted deep network's context-dependent updates be represented as a shared signal transformer, with variable depth via recurrence and analytic shortcut or parallel composition of predictable sequences? The objective is decision-level equivalence and deployment efficiency. The network may use a non-straight path in latent space, and early gains need not monotonically increase the target logit. This motivates distinguishing locally predictable transitions from indispensable nonlinear work.

## 2026-12-24 — early pilots

Digits: the original experiment held the first layer fixed, then trained a gain or distilled one residual layer from six. Teacher Top-1 agreement was about 93% even with an oracle nonnegative gain and about 99% with one-layer distillation. A supervised shallow control also reached about 99%; no advantage of gain was established. This was a one-call pilot. The original ZIP was unavailable at import; reconstructed source and new results match the previously displayed per-seed counts and are separately identified in pilot_digits.

XOR and tent composition: ordinary shallow, distillation, and amplified students were compared. XOR had a shallow analytical construction but gradient learning was unreliable. The repeated tent problem had high oscillation and all shallow students hovered near chance. This experiment was mistakenly limited to one execution; it is retained explicitly as a negative control. It does not invalidate the actual loop hypothesis.

## 2026-12-26 — Phase 1

Corrected experiments use at least two shared cell calls for all students. Analytical multi-stage teachers give exact labels; KD can include intermediate states. Neural route-conditioned jumps and scalar gains are compared against symbolic family-informed extraction (GF(2) for XOR; scalar piecewise-affine for tent). Exact fitted structured operators and manual constructions match teacher Top-1. Ordinary neural jumps did not preserve the complex targets. The ideal scalar oracle also demonstrates many non-collinear state updates, with tolerance specified in the code. Structured result is limited by the supplied operator family. Corrected final timings are in audited.csv, and initial/staged runs remain as records.

## Phase 2

Train separate Dense ReLU stages by gradient optimization using supervised intermediate states and known local wiring; extract responses on a grid and compose tables. Both tasks use the same basic table method. XOR achieves exact sampled agreement with a shared table and two loop updates. Tent interpolation yields exact sampled agreement with two indexed tables; a truly shared table disagrees on 8 out of 40,960 predictions. This refinement reused previously inspected test splits and is exploratory. Table storage for tent increases substantially. Full high-dimensional dense models remain an open issue.

## Phase 3

Teachers are trained on final class labels only using an input stem and four hidden residual stages. Projects into the teacher-head span plus principal directions and fits shared affine states by pooled least squares, selecting rank on validation. Composition from four to two calls retains all sampled student decisions, but the student differs from teacher on roughly 1% of predictions. Gaussian mixtures are comparatively simple; even the skip diagnostic has high agreement. Save model weights, original timings and the functional-API remeasurement (fair.csv, which is preferred for comparisons).

## Phase 4

Same shared projection and a bank of 1/2/4 affine maps fitted by input clusters. Two composed recurrent updates. Shell classification, noisy two spirals, and sklearn Digits show a speed/storage benefit. Four operators improve the spiral task from about 72% to 84% accuracy, far below the trained teacher (~99%). Routing overhead reduces large-batch speed. Digits accuracy is ~96% vs ~97% teacher. The measured live tensor storage excludes hidden workspaces and process RSS.

## Phase 5

Reuse Phase 4 teacher/data. Refit maps on pooled teacher states to allow each loop to choose a new map. A ridge predictor predicts four categorical routes from the initial projected state. Compare four dynamic steps, four predicted steps, and two precomposed predicted pairs. Their sampled final outputs may agree even when routes differ. Pair composition preserves all 84,170 sampled predictions of the predicted-sequence model; its median latency improves at batch 1 relative to predicted four-step execution, but grouping across 16 pair choices is slower at batch 128. Larger dictionaries cost weight memory. Accuracy relative to the original teacher remains imperfect and spiral accuracy remains around 86%. Fixed vs dynamic is partially confounded by different fitting partitions. The next experiment must isolate this.

## Import audit

All six recovered archive ZIPs passed CRC validation and were unpacked without modification of the experimental source/data. The original digits pilot was reconstructed and rerun. See generated benchmark tables and the archive audit for verification status. Verified counts: the Phase 1 authoritative audit contains 140 rows, the Phase 5 test count is 84,170 per method across seeds, and Phase 3 selected rank 64 in 17 of 20 runs. No claim of new GPU results, large-model results, retraining of all phases, or established novelty is made.

## Paired Phase 6 and replay

Audited 262 files and 405 historical metric rows at f53f7cd. Replayed the dense diagnostic including its labeled offline Oracle, symbolic XOR/tent extraction, response grids, all four projection dimensions, and Phase 4/5 routing. All 285 replayed phase rows matched archived accuracy and agreement. Pilot counts matched separately. These are selected replays using saved teachers where applicable. Historical generic Phase 1 training, refinement sweeps and full historical teacher retraining were not repeated.

Trained 15 fresh teachers and evaluated 780 paired CPU configurations. [Manuscript and error analysis](PHASE6.md) records the failed target and measurement definitions. No Phase 6 test outputs were used to choose models. The initial summary omitted full-test call averages due to positional slicing. Rebuilt it by field name from unchanged per-seed JSON. Retained low-rank failures. Transformer testing deferred pending resolution of depth and fidelity. No GPU available.

## Phase 6b

Predeclared protocol in bc587e4. Ran five fresh seeds per task, 75 fitted models and 300 CPU measurements. Nonlinear recurrent students met all gates on shell and spiral against ten-stage teachers. No method passed every Digits seed. The [report](PHASE6B.md) covers matched shallow controls, paired uncertainty, post hoc margin diagnostics and limitations. No GPU or Transformer work was performed.

## Phase 6c

Five Digits splits and 120 CPU measurements. Training-margin weighting improved mean agreement by 0.22 pp over uniform interpolation. No method passed all five seeds. Cross-class interpolation did not improve mean agreement. See [protocol and results](PHASE6C.md). The Transformer prerequisite remains open.

## Phase 6d

Compared five fresh Digits splits with equal-query uniform and bisected segment distillation. Confirmed much smaller teacher margins at bisected training points, but no consistent test fidelity gain or all-seed pass. See [protocol, measurements and analysis](PHASE6D.md).

## Phase 6e

Equal-query comparison of a uniform/bisected mixture and both controls on five new Digits splits. The mixture averaged 99.02% agreement with two all-batch passing seeds. Its paired interval versus uniform sampling crossed zero. See [report](PHASE6E.md).

## Phase 6f

Compared Gaussian pixel noise and subpixel translations with segment sampling under equal query and update budgets. Both local variants passed three of five seeds across all batches. Neither met the all-seed gate. [Protocol and results](PHASE6F.md).

## Phase 6g

Tested 25% and 50% original-image label mixing at fixed translation and distillation budgets. Neither raised the all-seed pass count. [Protocol and results](PHASE6G.md).

## Phase 6h

Paired final-state and three-point trajectory supervision against output-only distillation. Trajectory matching passed all batches on four of five fresh Digits splits and reduced KL. Seed 802 failed the accuracy and teacher agreement gates. [Protocol and results](PHASE6H.md).

## Phase 6i

Replicated trajectory matching on five fresh Digits splits and tested linear loss decay. Constant matching did not reproduce the four passing splits from Phase 6h. Decay passed three. [Protocol and results](PHASE6I.md).

## Phase 6j

Compared recurrent initialization by random weights, arithmetic teacher-block averaging and fitting teacher trajectories. Ridge improved initial validation fidelity most but did not improve final test agreement over random initialization. Teacher-block averaging passed four of five splits. [Protocol and data](PHASE6J.md).

## Phase 6k

Replicated average initialization and crossed it with frozen teacher endpoints. All four arms passed two of five seeds across all batch sizes. Verified the frozen maps exactly in the saved checkpoints. [Protocol and results](PHASE6K.md).

## Phase 6l

Crossed initialization with step-specific bias in a shared recurrent matrix. Average initialization plus individualized biases averaged 99.29% fidelity and passed all batches for four of five seeds. The causal effect of bias alone was uncertain. [Protocol and results](PHASE6L.md).

## Phase 6m

Added top-two margin matching and hinge objectives under matched training. Both averaged slightly lower agreement than the replication control. The control's 13 disagreements were all against the teacher runner-up. No condition passed every seed. [Protocol and results](PHASE6M.md).

## Phase 6n

Uncalibrated mean-initialized, step-bias control met all gates in 5/5 fresh Digits splits and all batches. Affine calibration did not improve fidelity. Use the fixed control for the Dense confirmation and proceed with staged Transformer FFN analysis. [Protocol and results](PHASE6N.md).

## Transformer FFN pilot

Started after the Phase 6n five-split Dense confirmation. The frozen-attention synthetic retrieval pilot matched every teacher decision with three applications of a shared FFN. Scope is a single contextual front end with an eight-FFN teacher stack and includes a depth-matched untied baseline. No latency or cache measurements yet. [Protocol and results](PHASE7_FFN.md).

## Transformer resource and attention pilots

The regenerated FFN pilot measured lower CPU latency and estimated peak tensor bytes on all paired cases. Including attention products, depth fell by 47.6%. Subsequently, shared two-stage causal attention matched all synthetic retrieval predictions from the four-stage teacher, with half its cached tensor bytes and exact cached/full Top-1 across token positions. [FFN](PHASE7_FFN.md) and [attention](PHASE7_ATTENTION.md) reports give definitions and limits.

## GPT-2 Small zero-shot baseline

Evaluated six-stage untied and six-call pair-shared compression on 20 short prompts. Cached and uncached greedy decisions matched for each model and the compressed models halved cached tensor bytes. Teacher fidelity and free generation failed under both zero-shot methods. [Protocol and outcomes](PHASE7_GPT2.md).

## GPT-2 Small stage-local distillation

Compared matched-initial untied and pair-shared 6-call students across five WikiText-2 samples. Local low-rank fitting improved held-out NLL and agreement relative to the initial models, but teacher Top-1 after training was only 8.33% and 10.52%, respectively. Cached and full-prefix decisions agreed internally on all measured steps. Free generation remained far from the teacher. [Protocol, evidence and limitations](PHASE7_GPT2_DISTILL.md).

## GPT-2 Small end-to-end continuation

Reproduced the local controls at all five seeds, then trained all six student stages against teacher logits. Both variants improved held-out NLL and teacher KL, while teacher Top-1 and greedy generation fidelity did not improve. Cached/full execution still matched for all tested tokens. [Protocol and results](PHASE7_GPT2_E2E.md).

## GPT-2 teacher-choice continuation

Adding a hard teacher-label term increased mean teacher agreement to 11.51% from 8.70%, with uncertainty across five matched seeds and worse NLL and KL. Generation fidelity remained low. Timed an actually trained folded shared checkpoint for the first time, with lower latency and peak tensor estimates than GPT-2 Small at all tested fixed-length batch sizes. [Results and limits](PHASE7_GPT2_CHOICE.md).

## GPT-2 shared call-depth comparison

Compared six versus eight shared calls on matched WikiText-2 samples and executed a same-session CPU comparison of trained checkpoints. Eight calls increased mean agreement from 11.51% to 13.80%, with a paired interval crossing zero and little free-generation gain. It consumed more time and stored more KV than six calls. Both remain far from the teacher generation target. [Results and limits](PHASE7_GPT2_DEPTH.md).

## GPT-2 frozen endpoint blocks at eight calls

Preserving the teacher's first and last blocks increased mean teacher Top-1 from 13.80% to 21.72% over five matched samples, with improved NLL and KL. Generation still diverged by its third token. The new construction has one additional unique block, and its CPU latency sometimes exceeded the teacher at low batch sizes. [Protocol and results](PHASE7_GPT2_ANCHOR.md).

## GPT-2 frozen endpoints at six calls

Transferred the frozen endpoint design to a six-call budget. Mean agreement reached 17.50% versus 11.51% for averaged six calls and 21.72% for anchored eight calls. NLL and KL improved in all paired six-call comparisons, but free generation still diverged immediately or after one token. The trained six-call endpoint model halved KV bytes and ran faster than the teacher on the measured fixed-context CPU workload. [Results and constraints](PHASE7_GPT2_ANCHOR6.md).

## GPT-2 fixed-data update budget and chunked KV checks

Extending the anchored six-call model to 48 global updates raised mean teacher Top-1 from 17.50% to 23.80% on the same five splits, with identical validation trajectories through update 12. Free generation remains well below the teacher. Actual trained weights passed four-token cache append against full logits after prefixes of 16, 64 and 128, retaining the twofold KV reduction. [Protocol and outcomes](PHASE7_GPT2_BUDGET.md).

## GPT-2 fixed-update data pool comparison

Expanded the 48-update six-call student's train pool from 32 to 128 windows. The original five-seed comparison showed no clear change in teacher agreement or free generation. Additional exact-disjoint windows showed higher agreement for one pair of reloaded checkpoints, which cannot establish broader seed robustness. [Protocol and results](PHASE7_GPT2_DATA.md).

## GPT-2 fixed student-rollout supervision

At fixed updates, replacing corpus suffixes with starting-student greedy continuations improved teacher agreement on separately generated rollout suffixes by 8.33 pp. Corpus agreement did not improve and free generation matched the teacher for fewer tokens on average. The comparison uses five optimization seeds with the same one starting checkpoint. [Protocol and results](PHASE7_GPT2_ROLLOUT.md).

## GPT-2 fixed-weight early/late span restoration

On five new input-window sets for one trained checkpoint, restoring the early teacher span improved agreement by 12.08 pp. Restoring the late span in isolation reduced agreement by 2.55 pp. Restoring both reproduces the teacher, showing strong interaction. These teacher-containing hybrids are diagnostics only. [Protocol and results](PHASE7_GPT2_SPLICE.md).

## GPT-2 asymmetric teacher span allocation

Under the same six-call graph, assigning four early and six late teacher blocks to the two shared pairs raised teacher-forced agreement from 23.80% to 24.79% across five matched seeds. Free generation still diverged early. Additional exact-disjoint input windows for the reloaded seed-1701 checkpoint pair showed a similar direction but higher hidden-state error. [Protocol and limits](PHASE7_GPT2_ASYMMETRIC.md).

## GPT-2 asymmetric call count at fixed teacher spans

Reallocated the middle calls from 2+2 to 3+1 while retaining both anchors and the same 5+5 teacher spans. Mean agreement increased 0.52 pp with a descriptive interval crossing zero, and mean greedy prefix did not change. Cache consistency held at all measured decode positions. [Protocol and results](PHASE7_GPT2_CALL_ALLOCATION.md).

## GPT-2 training adapter rank

At fixed six-call deployment shape and 48 steps, rank-64 adapters did not improve mean held-out agreement over rank 16. For the reloaded seed-1701 model the rank-64 result was better on original and alternate inputs, but the training-seed comparison was variable. Its folded matrix changes remained highly concentrated, with almost all energy in the first few singular directions. [Protocol and results](PHASE7_GPT2_ADAPTER_RANK.md).

## GPT-2 folded update spectral ablation

Truncated actual folded updates from the rank-16 and rank-64 seed-1701 checkpoints. One direction retains about 89–93% of matrix energy but loses nearly all teacher-agreement improvement. Two directions recover aggregate agreement while changing many individual decisions. Eight directions recover more than 98% of the original decisions on held-out windows. No deployment compression or generation-fidelity claim follows. [Protocol and results](PHASE7_GPT2_SPECTRAL_ABLATION.md).

## GPT-2 final LayerNorm calibration

On one frozen six-call checkpoint, calibrating the existing output LayerNorm improved NLL and teacher KL in all five sampled calibration sets. Teacher Top-1 rose modestly with uncertainty spanning zero. Greedy prefix fidelity did not improve. The update modifies only the existing 1,536 affine parameters and leaves cache shape unchanged. [Results](PHASE7_GPT2_NORM_CALIBRATION.md).

## GPT-2 final-block calibration

At equal update counts, adapting four final-block matrices alongside LayerNorm improved NLL and KL on all five matched splits. Teacher Top-1 averaged 25.57% versus 22.92% for LayerNorm calibration. The paired interval includes zero. Mean greedy prefix fell from 0.96 to 0.36 tokens across the same fixed prompts. Cache/full Top-1 remained consistent at all tested positions. The next controlled question is whether output-directed training on student continuations can improve early greedy decisions when confined to these same foldable weights. [Protocol and results](PHASE7_GPT2_FINAL_BLOCK.md).

## GPT-2 student-history final-block calibration

Changing corpus suffixes to fixed student-generated suffixes raised mean greedy prefix from 0.36 to 0.56 tokens, with a descriptive paired interval spanning zero and a median change of zero. Corpus teacher Top-1 fell from 25.57% to 23.23% and KL worsened in all five splits. Cache/full predictions still matched at all tested positions. These results leave the six-call GPT-2 fidelity problem open. A separate next test is whether small step-specific modulation of the reused middle transformations, motivated by the Dense step-bias result, improves fidelity at the same loop depth. [Protocol and results](PHASE7_GPT2_FINAL_ROLLOUT.md).

## GPT-2 residual step bias

On five new window sets for the same six-call checkpoint, alternating signs for a 1,536-parameter residual bias preserved the baseline's mean greedy prefix of 1.00 tokens. Repeating the bias reduced the prefix to 0.36 tokens and gave lower NLL and KL than alternating. Top-1 remained at 22–24%, and all 150 cached/full decisions matched within each arm. The result motivates testing input-dependent modulation with the same parameter budget against the repeated and alternating additive controls. [Derivation and results](PHASE7_GPT2_STEP_BIAS.md).

## GPT-2 input-dependent residual correction

At the same 1,536-parameter budget, modulating the residual correction with a bounded elementwise function of the MLP input yielded 23.44% teacher Top-1. Its paired comparison with repeated bias (23.91%) spanned zero and its distribution metrics were worse. All five fits preserved the baseline's one-token mean greedy prefix. All 150 cached/full predictions agreed internally. The next experiment will diagnose disagreements by teacher margin and student candidate rank to distinguish ambiguous decisions from cases requiring deeper changes to the recurrent transform. [Protocol and results](PHASE7_GPT2_INPUT_MODULATION.md).

## GPT-2 decision margin and candidate-rank audit

On 1,920 held-out token positions, input modulation improved teacher-in-Top-100 coverage from 77.03% to 79.69%. Top-1 changed from 19.95% to 20.68%, with the paired interval spanning zero. Restricting a reranker to the original top 100 cannot reach 99% on these windows even with perfect offline selection. About 27% of modulation errors had a student gap of at most one logit, whereas 44% put the teacher choice below rank 20. The next diagnostic is whether a simple offline probe can recover those missing candidates from intermediate states. [Derivation and audit](PHASE7_GPT2_DECISION_AUDIT.md).

## GPT-2 affine probes of intermediate states

The call-3 probe put 13.06% of the frozen student's missing teacher candidates into its Top-100, compared with 9.61% for an equal-capacity final-state probe. The paired gain was 3.44 pp. The probes also lost candidates, so overall Top-100 coverage fell relative to the original readout. None of the missing candidates reached Top-1. The next comparison will test retaining the original score as a skip connection and using the intermediate probe only as a regularized residual correction. [Protocol and results](PHASE7_GPT2_STATE_PROBES.md).

## GPT-2 skip-connected residual readouts

Call-3 and final-state residual readouts both improved teacher-forced Top-1 and net Top-100 coverage over the frozen six-call checkpoint. The equal-capacity comparison gave no clear Top-1 advantage to the intermediate source. Greedy prefix regressed in every fit even though cached/full Top-1 remained consistent. The next controlled experiment will test a gain selection rule with a greedy-prefix constraint on independent validation prompts, then measure its effect on held-out trajectories and teacher-forced fidelity. [Protocol and results](PHASE7_GPT2_RESIDUAL_READOUT.md).

## GPT-2 greedy generation constraint on gain selection

Adding a validation constraint on mean greedy-prefix fidelity changed gain selection in only one of five splits. The alternative gain passed validation but lost six matching tokens on that split's 24 test prompts. Across all split sets, the mean prefix was 0.333 tokens for gated selection versus 0.383 for corpus-only selection and 0.242 for the frozen baseline. The next test will compare prompt families and starting-context lengths under the same fitted variants to distinguish selection instability from sensitivity to the evaluation histories. [Protocol and results](PHASE7_GPT2_GENERATION_GATE.md).

## GPT-2 prompt sensitivity at fixed gains

At fixed fitted readouts, the corpus-selected correction changed mean matching prefix by −0.075, 0 and +0.100 tokens across paired WikiText contexts of 4, 8 and 16 tokens. The interval of the length interaction spans zero. The same correction lost 0.300 tokens on the fixed hand-written suite, with the decrease also present outside the five frequently reused prompts. The next test will compare a teacher-free, token-local margin constraint with a fixed global gain to see whether it can retain confidence on strong baseline decisions while allowing correction on weaker ones. [Protocol and results](PHASE7_GPT2_PROMPT_SENSITIVITY.md).

## GPT-2 token-local margin routing

A student-margin threshold matched the fixed correction's 26.93% teacher Top-1 while applying corrections to 86.67% of held-out corpus positions. It protected two cases that fixed correction broke and missed two cases fixed correction rescued. Free generation was nearly unchanged relative to fixed correction and still worse than the frozen baseline on the repeatedly used hand-written prompts. The next test is a pre-projection router trained offline on whether the correction helps or hurts. It can choose a residual gain from the hidden state before the tied vocabulary projection, avoiding the prototype's duplicate projection. [Protocol and results](PHASE7_GPT2_MARGIN_ROUTING.md).

## GPT-2 routing before vocabulary projection

A linear benefit predictor selected 29.01% of held-out corpus tokens for residual correction, using one vocabulary projection per call. Teacher Top-1 fell from 25.52% fixed to 22.55% routed. The router preserved more of the frozen student's matching prefix on the five fixed hand-written prompts, while WikiText mean prefix differed by −0.05 tokens from fixed correction. It retained 50 of 161 fixed rescues and avoided 54 of 74 failures. A follow-up should compare the learned masks with matched-rate random masks and margin controls on exactly the same fitted corrections, isolating routing skill from the effect of using fewer corrections. [Protocol and results](PHASE7_GPT2_HIDDEN_ROUTING.md).

## GPT-2 matched-rate routing controls

At identical correction counts, the learned mask averaged 22.55% teacher Top-1 versus 22.42% expected for exact-budget random and 22.50% for the lowest baseline margins. The paired intervals span zero, and the teacher-aware ceiling for choosing between the same two readouts is only 28.65%. Improving this selector alone cannot close the fidelity gap on these decisions. The next experiment will test direct teacher-output supervision for a residual readout at fixed inference shape, using the hidden-state-fit readout as the control. [Protocol and results](PHASE7_GPT2_MATCHED_ROUTING.md).

## GPT-2 direct output residual supervision

With the same affine shape and 12 updates from a common ridge initialization, output supervision averaged 26.09% teacher Top-1 versus 25.83% for hidden supervision and 26.09% for the ridge initialization. Validation KL favored the unchanged ridge in all five output runs. The Top-1 selection picked two updates at step 12, each for a one-position validation gain with worse KL. The next experiment will test a smaller update and a validation KL guard to distinguish unstable output updates from an objective-level limit. The initial inference-tensor autograd failures were preserved and the corrected five retries completed. [Protocol and results](PHASE7_GPT2_OUTPUT_READOUT.md).

## GPT-2 smaller output updates and KL selection

Reducing the learning rate tenfold lowered held-out teacher KL in every split relative to the standard update and ridge control, and improved Top-100 inclusion by 2.14 pp over ridge. It did not establish a teacher Top-1 gain or a consistent greedy generation gain. The validation KL guard did not change any selection. The next controlled test will combine the stable update with a teacher-winner ranking term to test whether improvements in candidate coverage can translate to Top-1 without losing the distribution fit. [Protocol and results](PHASE7_GPT2_STABLE_READOUT.md).

## GPT-2 winner ranking at the stabilized update rate

The winner hinge changed held-out teacher Top-1 from 26.77% to 26.87% versus soft supervision on the matched final residual readout. It recovered 58 previously missed decisions but broke 56, and all rescued teacher tokens were already in the soft model's Top-100. Distribution and generation differences between arms remain uncertain. The next controlled test will move direct output supervision into low-rank updates of the shared middle transforms and compare with a readout-only control, retaining the same six calls. [Protocol and results](PHASE7_GPT2_RANKED_READOUT.md).

## GPT-2 matched readout and recurrent update placement

At 393,216 trainable parameters per arm, folded updates to the shared middle blocks improved teacher Top-100 inclusion by 2.50 pp and lowered NLL by 0.111 nats/token relative to an output-side correction. Paired teacher Top-1 remained uncertain and neither matched the 99% target. The middle update preserved shared parameter identity with no extra deployed weights, while the experimental readout added a dense residual map. The next controlled test will split the same trainable budget between both sites and measure whether their candidate and ranking effects combine. [Protocol and results](PHASE7_GPT2_UPDATE_PLACEMENT.md).

## GPT-2 split update budget

At the same 393,216 training parameters, splitting the update across readout and shared middle yielded 24.58% teacher Top-1, versus 24.32% for readout and 23.75% for middle on the same five exploratory splits. Paired intervals against both controls span zero. The split arm lost 2.71 pp of candidate coverage relative to middle in a paired comparison, with a loss in every split. All 870 cached/full choices agreed in the split arm. A subsequent test should hold the middle placement fixed and expand training exposure on fresh splits to test whether limited data and updates explain its low Top-1. [Protocol and results](PHASE7_GPT2_SPLIT_BUDGET.md).

## GPT-2 factorial middle-update exposure

On five fresh split seeds, expanding the candidate pool from 32 to 128 or the horizon from 12 to 24 yielded uncertain teacher Top-1 effects. The largest condition averaged 26.46% and saw only 36.2 distinct windows at its selected checkpoints. More updates at the larger pool lowered teacher KL on all five splits while lowering the mean greedy prefix on the fixed hand-written prompts. The next comparison should control how many distinct windows the optimizer actually sees, using without-replacement and repeated schedules at the same update count, to isolate diversity from longer optimization. [Protocol and results](PHASE7_GPT2_MIDDLE_EXPOSURE.md).

## GPT-2 novel versus repeated training windows

After an identical 12-update prefix, replace the repeated 24-window schedule with 24 fresh windows at equal optimizer exposure. The novel branch averaged 26.09% teacher Top-1 versus 25.10% with repetition, with a paired interval crossing zero. Its mean WikiText greedy prefix increased by 0.108 tokens, while the hand-written prompt comparison remained uncertain. Both arms retained exact cache/full Top-1 on all tested decisions. A follow-up will hold the novel-window schedule fixed and compare corpus histories with student-generated histories in the second half, targeting generation without introducing test-time teacher access. [Protocol and results](PHASE7_GPT2_WINDOW_DIVERSITY.md).

## GPT-2 rollout histories at a matched training fork

After an exactly reproduced 12-update prefix, replace the second-half corpus suffixes with tokens generated by the current student. Under the same source windows and optimizer budget, teacher Top-1 changed by +0.05 pp and WikiText greedy prefix by −0.083 tokens. Both paired intervals include zero. The intervention changed 162–164 of 168 eligible input positions per split, so lack of exposure does not explain the result. The next test will keep corpus histories and select training windows according to teacher–student candidate recall errors, using only training data and matched update counts. [Protocol and results](PHASE7_GPT2_FORK_ROLLOUT.md).

## GPT-2 training-window mining by missing teacher candidates

Mining from 104 training candidates at the common step-12 fork raised selected-window misses from 3.41 to 5.78 per 16 positions. Held-out teacher Top-1 changed by +0.05 pp and Top-100 by +0.83 pp relative to uniform selection. Both paired intervals span zero. Two splits selected the identical pre-fork checkpoint in both arms, and extra mining cost was substantial. The next controlled test will keep sampled windows identical and weight individual training decisions by teacher confidence and candidate error, reducing the distribution shift caused by replacing whole windows. [Protocol and results](PHASE7_GPT2_CANDIDATE_MINING.md).

## GPT-2 confidence and candidate-error token weighting

With identical windows and update order, weighting the 22–33 confident missing-candidate positions per split changed held-out teacher Top-1 by +0.10 pp and Top-100 by −0.42 pp relative to uniform loss. Both descriptive paired intervals span zero. The tested curriculum and loss weighting therefore leave the fidelity gap open. The next controlled comparison should focus on the repeated state transformations by adding intermediate trajectory targets to global shared-middle training, with the same output loss and six-call graph as control. [Protocol and results](PHASE7_GPT2_TOKEN_WEIGHTING.md).

## GPT-2 global training with aligned intermediate targets

Adding an aligned trajectory term to the shared middle fit reduced normalized state error on every split. Teacher Top-1 increased from 24.58% to 25.68%, with a paired interval crossing zero. Seventeen of the 21 additional matched decisions came from one split where output-only validation selected the frozen checkpoint and trajectory selected step 12. The next test will compare matched checkpoints on the same held-out windows using a preregistered step and validation rule in separate analyses, to distinguish better intermediate learning from better checkpoint eligibility. [Protocol and results](PHASE7_GPT2_GLOBAL_TRAJECTORY.md).

## GPT-2 checkpoint-controlled trajectory supervision

On five fresh CPU splits, the fixed 24-update trajectory arm reduced aligned state NMSE by 0.00148 and changed teacher Top-1 by +0.21 pp [−0.37, +0.79]. The validation-selected Top-1 contrast was +0.36 pp [−0.34, +1.07]. WikiText greedy prefix was tied in both comparisons, and cached and uncached token choices matched at every measured position. The next ablation will isolate the latest supervised boundary to test whether equal weighting across four boundaries dilutes output-relevant signal. [Protocol and results](PHASE7_GPT2_CHECKPOINT_CONTROL.md).

## GPT-2 latest-boundary supervision

At 24 updates over five fresh CPU splits, latest-only supervision changed teacher Top-1 by −0.10 pp [−0.28, +0.07] versus supervision at four boundaries. Latest-only reduced call-5 normalized error versus output-only, but the four-boundary arm reached a slightly lower mean error at call 5. Greedy prefix means tied and all measured cached token choices matched uncached decoding. The next diagnostic will test whether the student suffix's sensitivity to state error explains the weak connection between state NMSE and teacher ranking. [Protocol and results](PHASE7_GPT2_LATEST_BOUNDARY.md).

## GPT-2 terminal suffix sensitivity

In a five-set frozen-checkpoint Oracle, the gradient component of the teacher state correction recovered 72 of 86 original next-token misses. The equal-norm and equal-state-error controls recovered none. The margin contrast versus the equal-norm control was +9.33 logits [7.87, 10.79]. The full-state swap matched 120 of 120 teacher winners. Training-only directional supervision is the next test of whether the signal generalizes when the teacher is absent from inference. [Protocol and results](PHASE7_GPT2_SUFFIX_SENSITIVITY.md).

## GPT-2 train-only decision-direction distillation

On five fresh CPU splits at 24 updates, replacing the call-5 MSE penalty with a train-only fixed-margin projection changed teacher Top-1 by +0.31 pp [−0.91, +1.53] across positions and −1.67 pp [−4.50, +1.17] at the supervised position. WikiText greedy prefix and candidate recall differences were inconclusive. All measured cache decisions matched uncached execution. The next experiment will instrument projected train and validation error to separate fit failure from transfer failure, and test whether distributing the supervised positions changes the result. [Protocol and results](PHASE7_GPT2_DIRECTIONAL_DISTILL.md).

## GPT-2 directional coverage and transfer

At step 24, targeted projection error was approximately 81% of the frozen anchor on training and validation windows in both arms. Four-position supervision changed teacher Top-1 by +0.47 pp [−0.15, +1.09] versus last-only supervision. The initial aggregate audit rejected one repeated test window across two seeds. The raw trials were retained and the primary aggregate counts that window once. The result points to a distinction between reducing a selected margin error and recovering a full-vocabulary winner. The next matched test will vary the competitor set and include an output-only control to attribute projection improvements. [Protocol and results](PHASE7_GPT2_DIRECTIONAL_COVERAGE.md).

## GPT-2 multiple-rival margin projections

Over five disjoint held-out samples, four rivals versus one changed all-position teacher Top-1 by −0.21 pp [−0.91, +0.49]. The output-only control already reduced validation projection error to 87.4% of its frozen anchor value. Four rivals changed that ratio by −0.00208 [−0.00679, +0.00263] relative to output-only. All measured cached token choices matched full execution. The next capacity test will keep the same shared deployment graph and output objective while comparing adapter updates with updating the full tied middle blocks. [Protocol and results](PHASE7_GPT2_MULTIPLE_RIVALS.md).

## GPT-2 full tied-middle optimization

All fitted graphs retained the same six calls, tied pairs and 67,736,832 unique deployed parameters. Updating all 14,175,744 middle weights at 0.00003 tied the rank-16 comparator at 27.09% held-out teacher Top-1. The 0.0001 arm reached 28.10%, with a +1.01 pp [−1.45, +3.46] paired contrast versus rank 16 and no clear validation advantage. The primary aggregate counts one repeated test window once. To test a data-exposure explanation, the next experiment will compare more distinct training windows against cycling a smaller pool with the same extended full-weight update budget. [Protocol and results](PHASE7_GPT2_FULL_MIDDLE.md).

## GPT-2 full-weight window exposure

Five seeds shared the first 24 updates and ran to 72 updates with either 48 repeated windows or 144 distinct windows. Both matched 526 of 1920 test decisions, a paired difference of 0.00 pp [−2.08, +2.08]. The effect on test KL was −0.0285 [−0.0715, +0.0145]. Agreement changed substantially on the pools receiving additional exposure, with uncertain independent transfer. The next matched experiment will vary winner-hinge weight at the same window schedule to test the tradeoff with output distribution and free generation. [Protocol and results](PHASE7_GPT2_FULL_EXPOSURE.md).
