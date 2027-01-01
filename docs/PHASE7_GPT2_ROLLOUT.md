# GPT-2 distillation on student-generated continuations

Compare two continuations of the same trained six-call anchored checkpoint (training seed 1701, 48-update budget). Sample the same 32 official WikiText-2 training windows used by that checkpoint. Corpus retains the 17 original tokens. Rollout preserves the first nine tokens and replaces the last eight with greedy tokens from the frozen starting student. Generate that data once per run before either update arm. Label both sets with the teacher at their actual prefixes. Use the same factor initialization, update sampler, 16 updates, hard/soft objective and original-corpus validation temperature-two KL. The comparison changes only the teacher-input suffix distribution and its teacher labels. All 16 input positions contribute to the loss. Student-rollout cache queries are additional offline work. The frozen rollout policy and validation protocol do not adapt to the new student.

Run five optimization seeds from this one fitted starting checkpoint. The results measure variation in optimizer order and adapter initialization, not five independent starting checkpoints. Test on the original 24 windows and on their student-generated versions, neither used in the continuation training. The rollout version is intentionally off the original corpus distribution. Its NLL scores generated tokens and should not be interpreted as corpus perplexity. Evaluate free greedy teacher-prefix matching on the fixed prompt set and verify each updated student's own cached/full agreement. All arms have the same deployed graph and there is no new latency benchmark.

```bash
for seed in 1801 1802 1803 1804 1805; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_rollout \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
    runs/gpt2-rollout-new "$seed"
done
```

[Checkpoint reconstruction](PHASE7_GPT2_BUDGET.md) and [source hashes](PHASE7_GPT2_DISTILL.md).

Recompute the paired tables and suffix positions that can see a generated token:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.verify_gpt2_rollout \
  evidence/p7-gpt2-rollout --suffix-audit runs/gpt2-source runs/wikitext2 \
  runs/gpt2-budget/1701-anchor6-48.pt
```

The audit independently regenerates the fixed student-derived test windows, verifies their hash and recomputes teacher choices. It scores positions 9 through 15 (zero-based) separately from the shared nine-token input prefix. The output includes a reference measurement of the starting checkpoint. Training times are concurrent CPU wall times and exclude offline rollout generation and labeling.
