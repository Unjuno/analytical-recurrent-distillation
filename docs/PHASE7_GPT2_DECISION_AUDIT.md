# GPT-2 teacher margins and candidate ranks

Use five held-out WikiText-2 window sets, seeds 2101–2105, to diagnose the frozen six-call student and its five fitted input-modulation variants. Pair each evaluation set with the previously fitted modulation run 100 seeds earlier. Each set contains 24 windows and 16 next-token decisions per window. The teacher provides offline reference logits. There is no training, validation selection, Oracle inference path or deployment timing in this experiment. Teacher- and student-forced generation are outside this token-level audit. Each comparison scores both models on identical corpus histories.

For teacher logits (t), student logits (s), and teacher winner (y), define teacher margin (m=t_y-\max_{j\ne y}t_j), student gap (g=\max_j s_j-s_y), and student rank (r=1+|\{j:s_j>s_y\}|). Record ties explicitly. An arbitrarily small increase beyond (g/2) in the per-logit sup-norm budget allows a suitable perturbation to give (y) a unique win. Any budget strictly below (g/2) cannot do so. This is an offline geometric diagnostic. A practical perturbation must choose the correction without knowing (y).

The shift-invariant sup error is (e=(\max_j(s_j-t_j)-\min_j(s_j-t_j))/2), the minimum sup-norm error after adding a constant to every student logit. If (m>2e), the student necessarily chooses the teacher winner, since subtracting two logit errors can change their difference by at most (2e). This sufficient condition can fail even when the winner agrees. The verifier checks it token by token. For reporting, fix teacher-margin bins at 0.25, 1 and 2 logits, and student-rank bins at 1, 5, 20 and 100. An offline teacher-in-top-k rate is a candidate-set coverage diagnostic. It assumes perfect teacher-aware selection inside the student's candidates and does not measure a deployable reranker. Low teacher margins and low student gaps are consistent with decisions being susceptible to small changes. High student ranks expose the limits of a small candidate set even if the teacher margin is large.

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
