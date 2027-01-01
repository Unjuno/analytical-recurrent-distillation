# Student-generated histories at the novel-window fork

Reuse the [novel-window control](PHASE7_GPT2_WINDOW_DIVERSITY.md) at the same five split seeds, window order, optimizer schedule, loss, validation rule, and shared rank-16 middle adapters. Verify the identical initial 12-update trajectory. For each of the 24 second-half windows, retain the first nine tokens and let the student at the actual step-12 fork generate the last eight greedily. This uses the parameters at step 12, regardless of which shorter checkpoint validation selects. Fix these continuations for the remaining updates. The teacher scores the resulting prefixes offline. The training pass uses positions 0–15 of each 17-token window and therefore consumes seven of the eight generated tokens as conditioning inputs. Corpus and rollout arms both complete 24 updates over 48 window presentations. The data transformation changes token histories, not which source windows are used.

Unlike earlier rollout experiments that sampled from a frozen starting checkpoint, this intervention samples after a common training prefix, then resumes the same optimizer state. It does not refresh rollouts after each update. Validation and test histories stay on the original corpus. This is an exploratory, exact-paired comparison on previously evaluated test sets. The primary hypothesis is that student-generated histories improve greedy continuation fidelity without reducing teacher-forced Top-1. A competing outcome is that replacement of natural corpus histories reduces useful training supervision or teaches continuations after errors that have already occurred. Measure teacher Top-1, Top-100, KL, NLL, actual next-token accuracy and mean six-token greedy matching prefix on WikiText and the same five hand-written test prompts. No teacher is queried at deployment.

Report and verify the changed input tokens, original-window hashes, exact schedule and common-prefix outputs. Evaluate the folded six-call student, verify shared parameter identity and compare cached/full decisions. This study does not benchmark deployment latency or peak memory.

```bash
for seed in 3201 3202 3203 3204 3205; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_middle_exposure \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
    runs/gpt2-fork-rollout-new "$seed" --fork-rollout
done
python -m ard6.verify_gpt2_fork_rollout \
  runs/gpt2-fork-rollout-new evidence/p7-gpt2-window-diversity
```
