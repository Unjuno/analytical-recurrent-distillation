# Confidence and candidate-error weighting at a GPT-2 training fork

Keep the sampled training windows, ordering, minibatches, optimizer and tied middle update fixed. Both arms run the same first 12 updates, then see the same 24 novel training windows in the second 12. At the fork, score the 384 positions in those novel windows. Give loss weight three to a position when the teacher Top-1 logit is at least one unit above its runner-up and that teacher winner is outside the student's Top-100. All other positions and the first 12 updates use weight one. The weights are computed once from the step-12 student and the offline teacher, and remain fixed for the second half.

In each later minibatch, divide the weighted sum of the soft-distribution and winner-hinge losses by the sum of weights. This controls gross gradient scale while changing which directions receive emphasis. Both arms use 24 updates, the same 393,216-parameter adapter and KL-guarded validation checkpoint selection as the [window-mining experiment](PHASE7_GPT2_CANDIDATE_MINING.md). Only the weighted arm adds a student pass through the already selected windows to compute weights. It uses no extra unique teacher-labeled windows. The checkpoint and six-call inference graph are unchanged in form, with the learned factors folded into shared matrices.

The hypothesis is that emphasizing confident teacher tokens that the student ranks poorly can improve candidate recall and choice agreement without replacing easy contexts. A competing outcome is that rare, hard positions remain unlearnable within the budget and that weighting trades away other decisions. Use five fresh seeds 3401–3405 on official WikiText-2 partitions, test against the paired uniform arm, and record teacher Top-1, Top-100, KL, NLL, actual accuracy, and greedy prefix on corpus and fixed hand-written prompts. Inspect how many positions actually receive weight three. Evaluation includes cache/full consistency and preserves inference teacher independence. No deployment timing or peak-memory benchmark is run.

```bash
for seed in 3401 3402 3403 3404 3405; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_candidate_mining \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
    runs/gpt2-token-weighting-new "$seed" --token-weighting
done
python -m ard6.verify_gpt2_candidate_mining \
  runs/gpt2-token-weighting-new evidence/p7-gpt2-candidate-mining --token-weighting
```
