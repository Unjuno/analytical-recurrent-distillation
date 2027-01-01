# Sharing computations across depth in analytical recurrent distillation

## Abstract

We study whether a trained teacher's sequential transformations can be approximated by repeated applications of shared student weights. The deployment goals combine teacher decision agreement, task accuracy, sequential depth, latency and stored state. A recurrent Dense student passed the joint gates on five held-out Digits splits. Shared Transformer FFN and causal attention students also preserved decisions on synthetic retrieval. GPT-2 Small showed a different tradeoff. A six-call anchored student reduced block depth, KV occupancy and measured CPU resource use, while teacher next-token agreement and greedy continuation fidelity remained far below the targets. Readout and routing ablations expose missed teacher candidates as well as unstable ranking. These observations delimit the settings in which shared recurrence has preserved behavior in our experiments.

## Method and error checks

A student consists of an encoder, an iterative transformation with tied weights, and a readout. Calls may use a step-specific bias or a conditional correction while sharing the main matrix. For a predictable affine segment, compose two transitions by replacing their successive applications with one affine map. If the first map is A₁h+b₁ and the second is A₂h+b₂, the composed matrix and offset are A₂A₁ and A₂b₁+b₂. With nonlinear or state-dependent transitions, retain the original calls unless the approximation is justified for the selected input. The archived experiments test both composition and the remaining routing operations on the sequential path. [Theory and derivations](THEORY.md).

For an error check on a proposed segment, suppose teacher stage i is Lᵢ-Lipschitz on the states being compared, and the local student error at the student input is bounded by εᵢ. If eᵢ denotes the state deviation after stage i, the triangle inequality gives eᵢ ≤ Lᵢeᵢ₋₁ + εᵢ. Repeated application yields the product-weighted sum of the local bounds, plus the propagated initial error. This statement assumes aligned states and a valid Lipschitz bound along the tested trajectories. It gives no guarantee if the local errors are unknown. For a fixed teacher decision, an error below half the teacher's winning logit margin in sup norm preserves the winner. The constant-shift-invariant variant in the GPT-2 audit certified no observed positions, even where the actual decisions agreed. This provides a check on the usefulness of the bound as well as its correctness. [Decision margin audit](PHASE7_GPT2_DECISION_AUDIT.md).

## Experimental protocol

Use a separate training, validation and test partition. Fit parameters on training data and select configurations on validation. Report teacher Top-1 against task accuracy, probability divergence and state error where applicable. Count shared weights once for storage and count every invocation for execution. For CPU measurements compare the same batches and time the whole chosen inference path. Peak tensor estimates exclude opaque backend workspaces and process RSS. Preserve per-seed records and failed trials. Descriptive intervals across splits do not establish cross-dataset guarantees. [Reproduction index](REPRODUCIBILITY.md).

## Results

| Setting | Fidelity result | Resource or scope result |
| --- | --- | --- |
| Digits Dense confirmation | Mean teacher Top-1 99.64%, minimum 99.33%, largest accuracy drop 0.44 percentage points | Joint gates passed all five splits and all four measured CPU batch sizes. [Protocol](PHASE6N.md) |
| Synthetic Transformer FFN | 5,120 held-out sequences matched the teacher's Top-1 | Eight teacher FFN calls became three shared calls. End-to-end graph depth also includes surrounding operations. [Protocol](PHASE7_FFN.md) |
| Synthetic causal attention | All five test splits achieved 100% agreement, with cached and full Top-1 identical at every tested position | At six tokens the student cache used 3,072 bytes per sequence versus 6,144 for the teacher. [Protocol](PHASE7_ATTENTION.md) |
| GPT-2 Small, six-call anchored | A longer initial distillation budget reached 23.80% mean teacher Top-1. Multi-token cache append matched full execution | 12 teacher block calls became six. Cache bytes halved in the tested fixed workloads. [Protocol](PHASE7_GPT2_BUDGET.md) |
| GPT-2 Small, modulated readout | 23.44% teacher Top-1 on the corresponding exploratory split sets | Batch-128 CPU peak tensor estimates fell 41.5% on prefill and 44.8% on cached decode. This one-session timing does not establish quality-equivalent deployment. [Protocol](PHASE7_GPT2_INPUT_MODULATION.md) |

## GPT-2 failure analysis

KV consistency measures whether a student's cache reproduces its own full computation. It can hold while the student's choices diverge from the teacher. The rank audit found teacher winners outside a modulated student's top 100 on roughly one fifth of evaluated corpus positions. A selector confined to those candidates cannot recover those decisions. Affine intermediate probes recovered some missing candidates but also displaced others. In a later readout-versus-middle update comparison, a fixed trainable parameter budget gave stronger candidate inclusion to the middle update, with no clear Top-1 advantage. Splitting that budget between sites did not retain the middle-only coverage advantage. [Candidate audit](PHASE7_GPT2_DECISION_AUDIT.md) · [Intermediate probes](PHASE7_GPT2_STATE_PROBES.md) · [Update placement](PHASE7_GPT2_UPDATE_PLACEMENT.md) · [Split budget](PHASE7_GPT2_SPLIT_BUDGET.md).

The resulting counterhypotheses are testable. Short training or sparse window coverage may prevent a trainable shared correction from recovering the teacher, even if the recurrent state retains useful information. A competing explanation is that the tied transformation and frozen backbone limit achievable fidelity. The factorial exposure study controlled pool size and update horizon without changing the deployed graph. Its largest condition averaged 26.46% teacher Top-1, with uncertain isolated factor effects and lower KL with longer updates at the larger pool. Readout-only loss and routing tests constrain some alternative explanations, but do not establish an architectural impossibility. [Exposure protocol and results](PHASE7_GPT2_MIDDLE_EXPOSURE.md) · [Research log](RESEARCH_LOG.md).

## Limitations

The strongest Dense result is confined to the tested Digits configuration, with a reused finite corpus. Synthetic Transformer tasks are deliberately narrow. GPT-2 experiments use one small teacher family, short prompts, mostly CPU execution, and frequently one frozen starting checkpoint. Results vary across validation/held-out splits and prompt families. The archived evidence supports measurements of these configurations. It does not establish novelty, general language-model performance, or resource and fidelity parity for GPT-2.
