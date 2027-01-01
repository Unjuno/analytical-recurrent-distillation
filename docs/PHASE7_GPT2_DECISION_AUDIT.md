# GPT-2 teacher margins and candidate ranks

Use five held-out WikiText-2 window sets, seeds 2101–2105, to diagnose the frozen six-call student and its five fitted input-modulation variants. Pair each evaluation set with the previously fitted modulation run 100 seeds earlier. Each set contains 24 windows and 16 next-token decisions per window. The teacher provides offline reference logits. There is no training, validation selection, Oracle inference path or deployment timing in this experiment. Free autoregressive generation is outside this token-level audit. Each comparison scores both models on identical corpus histories.

For teacher logits $t$, student logits $s$, and teacher winner $y$, define teacher margin $m=t_y-\max_{j\ne y}t_j$, student gap $g=\max_j s_j-s_y$, and student rank $r=1+|\{j:s_j>s_y\}|$. Record ties explicitly. An arbitrarily small increase beyond $g/2$ in the per-logit sup-norm budget allows a suitable perturbation to give $y$ a unique win. Any budget strictly below $g/2$ cannot do so. This is an offline geometric diagnostic. A practical perturbation must choose the correction without knowing $y$.

The shift-invariant sup error is $e=(\max_j(s_j-t_j)-\min_j(s_j-t_j))/2$, the minimum sup-norm error after adding a constant to every student logit. If $m>2e$, the student necessarily chooses the teacher winner, since subtracting two logit errors can change their difference by at most $2e$. This sufficient condition can fail even when the winner agrees. The verifier checks it token by token. For reporting, fix teacher-margin bins at 0.25, 1 and 2 logits, and student-rank bins at 1, 5, 20 and 100. An offline teacher-in-top-k rate is a candidate-set coverage diagnostic. It assumes perfect teacher-aware selection inside the student's candidates and does not measure a deployable reranker. Low teacher margins and low student gaps are consistent with decisions being susceptible to small changes. High student ranks expose the limits of a small candidate set even if the teacher margin is large.

```bash
for seed in 2101 2102 2103 2104 2105; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_decision_audit \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
    evidence/p7-gpt2-input-modulation runs/gpt2-decision-audit-new "$seed"
done
python -m ard6.verify_gpt2_decision_audit \
  runs/gpt2-decision-audit-new evidence/p7-gpt2-input-modulation
```

The paired intervals are descriptive and summarize variation across five window sets and fitted bias vectors from one starting checkpoint. The verifier records exact repeated token windows. Positions within a window and outcomes across models are dependent.

## Results

| Student | Teacher Top-1 | Teacher in student Top-5 | Top-20 | Top-100 |
| --- | ---: | ---: | ---: | ---: |
| Frozen | 19.95% | 46.93% | 63.70% | 77.03% |
| Input modulation | 20.68% | 48.75% | 64.95% | 79.69% |

Modulation improved candidate coverage by 1.82 pp at Top-5 (descriptive paired 95% t interval +0.83 to +2.82 pp), 1.25 pp at Top-20 (+0.24 to +2.26) and 2.66 pp at Top-100 (+1.82 to +3.49). Top-1 changed by +0.73 pp (−0.11 to +1.57). Even a perfect teacher-aware selector restricted to the modulated student's top 100 would score at most 79.69% on these 1,920 positions. Nine student target scores were tied across the two arms, and the teacher had a tied maximum on one evaluation position. No student tie crossed a reported candidate cutoff.

Across sets, a mean 44.18% of modulated-student mistakes put the teacher token below rank 20. A mean 27.18% had a student gap of at most one logit. For those decisions a teacher-aware perturbation with just over 0.5 logits of coordinatewise budget suffices, though it establishes no way to predict the correction. The mean of the five median wrong-decision gaps was 2.34 logits. On the 216 positions where the teacher's winning margin was at least two logits, modulation matched 56 (25.93%), compared with 54 for the frozen student (25.00%). The modulated student placed 40 of those 216 high-margin teacher winners below rank 100. The sufficient whole-vocabulary sup-norm condition certified zero positions for either model. That bound is too loose to explain even the observed agreements here.

The audit found no repeated exact windows among the five evaluation sets. The results suggest separating candidate recall from ranking fidelity before fitting another output-only correction. They do not identify which intermediate transformation causes low recall. An offline readout probe on the unchanged intermediate states could test whether teacher-token information can already be recovered from those states or whether changing the recurrent transform is necessary for this probe class.

[Token-level JSON, paired summaries and margin-by-rank counts](../evidence/p7-gpt2-decision-audit).
