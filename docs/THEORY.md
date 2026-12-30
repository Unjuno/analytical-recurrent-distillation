# Theory and research hypothesis

## Motivation

Mechanistic interpretability identifies localized circuit roles, but residual states can follow non-monotone trajectories. The net effect of a layer is context dependent and its update need not point toward the final prediction. This motivates predicting when a sequence of transformations can be shortened without crossing the teacher's decision boundary. A fixed top-1 token need not imply a stable full distribution or a compatible future KV cache.

Let the teacher residual update be x_{l+1}=x_l+F_l(x_l). Skipping a block changes its final output by G(x+F(x))-G(x), where G is the remaining computation. For differentiable G this has first-order approximation J_G(x)F(x), with a higher-order remainder. Small direct updates or apparently cancelling updates are not sufficient to certify a skip.

## Amplification and sharing

If a sequence's total residual update is collinear with its first update v, the endpoint is x+alpha*v. For v != 0, the unconstrained least-squares gain for target y is alpha=(v^T(y-x))/(v^T v); under a nonnegative-gain constraint take its maximum with zero. This uses the target and is therefore an offline oracle. A learnable gain must be predicted without running the teacher at inference.

Top-1 preservation is weaker than logit equality. If target index i maximizes the original scores z, and the error is e, it remains the unique maximizer precisely when e_j-e_i < z_i-z_j for every j != i. A sufficient bound is ||e||_infinity < half the original Top-1 margin. Sampling, gradients, and future-token cache effects still depend on other information.

For shared recurrent state z(t), choose an operator F_theta and execute z(t+1)=F_theta(z(t)) or z(t)+alpha(t)F_theta(z(t)). A common parameter set does not bound the number of recurrent iterations. The purpose of distillation is to learn effective transformations from known teacher trajectories.

## Projection and composition

Given P in R^(d x r) with orthonormal columns, use z=P^T x. Phase 3 builds P from teacher output directions and pooled principal directions, then fits a shared affine transition per all teacher stages. Phases 4-5 fit multiple affine transitions conditioned on the state.

For F_i(z)=A_i z+b_i and F_j(z)=A_j z+b_j,

F_j(F_i(z)) = A_j A_i z + A_j b_i + b_j.

Each A has shape r x r and each b has length r. For the homogeneous augmented column [z;1], the matrix [A b;0 1] represents the same update. Multiplication is associative, but matrices need not commute. Ordered products can be computed offline given the sequence, and a fixed affine map can be squared repeatedly. A closed form alone does not imply lower total arithmetic or latency.

For arbitrary nonlinear functions, function composition is still associative, but a compact representation of the composite is not guaranteed. Predicted operator sequences can disagree with dynamic feedback, and their routing, memory and approximation costs must be measured. A finite dictionary with K basic operators may have K^2 ordered pairs. The selective dictionary, routing and fallback problem is the focus of Phase 6.

A constant shared affine loop can be fused fully in algebra; the two-step recurrence is retained as the proposed architecture and as preparation for state-dependent nonlinear updates. A fused control helps quantify attainable latency.

## Limitations and related fields

System identification, model reduction, numerical analysis, recurrent networks, distillation, conditional computation and parallel scans are relevant. A targeted prior-art review is an open task. Phase 1 explicitly assigns task-specific families (GF(2) and scalar piecewise-linear). Phase 2 explicitly uses grid tables and interpolation. Later experiments explicitly assume affine operators in a projected space, with K-means routing. None demonstrates universal automatic discovery of analytic structure.
