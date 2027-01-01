# Student-generated histories at the novel-window fork

Reuse the [novel-window control](PHASE7_GPT2_WINDOW_DIVERSITY.md) at the same five split seeds, window order, optimizer schedule, loss, validation rule, and shared rank-16 middle adapters. Verify the identical initial 12-update trajectory. For each of the 24 second-half windows, retain the first nine tokens and let the student at the actual step-12 fork generate the last eight greedily. This uses the parameters at step 12, regardless of which shorter checkpoint validation selects. Fix these continuations for the remaining updates. The teacher scores the resulting prefixes offline. The training pass uses positions 0–15 of each 17-token window and therefore consumes seven of the eight generated tokens as conditioning inputs. Corpus and rollout arms both complete 24 updates over 48 window presentations. The data transformation changes token histories, not which source windows are used.

Unlike earlier rollout experiments that sampled from a frozen starting checkpoint, this intervention samples after a common training prefix, then resumes the same optimizer state. It does not refresh rollouts after each update. Validation and test histories stay on the original corpus. This is an exploratory, exact-paired comparison on previously evaluated test sets. The primary hypothesis is that student-generated histories improve greedy continuation fidelity without reducing teacher-forced Top-1. A competing outcome is that replacement of natural corpus histories reduces useful training supervision or teaches continuations after errors that have already occurred. Measure teacher Top-1, Top-100, KL, NLL, actual next-token accuracy and mean six-token greedy matching prefix on WikiText and the same five hand-written test prompts. No teacher is queried at deployment.

Report and verify the changed input tokens, original-window hashes, exact schedule and common-prefix outputs. Evaluate the folded six-call student, verify shared parameter identity and compare cached/full decisions. The rollout fit wall time includes the step-12 student generation and teacher scoring pass. The archived corpus fit time excludes its up-front teacher scoring. This study does not benchmark deployment latency or peak memory.

```bash
for seed in 3201 3202 3203 3204 3205; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_middle_exposure \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
    runs/gpt2-fork-rollout-new "$seed" --fork-rollout
done
python -m ard6.verify_gpt2_fork_rollout \
  runs/gpt2-fork-rollout-new evidence/p7-gpt2-window-diversity
```

## Results

| Second-half training history | Teacher Top-1 | Teacher Top-100 | Teacher KL | WikiText greedy prefix | Hand-written greedy prefix |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original corpus | 26.09% | 81.09% | 2.086 | 0.525 | 0.44 |
| Step-12 student rollout | 26.15% | 80.83% | 2.091 | 0.442 | 0.48 |

Rollout changed teacher Top-1 by +0.05 pp (descriptive paired 95% interval −1.87 to +1.97 pp), Top-100 by −0.26 pp (−0.77 to +0.25 pp) and KL by +0.005 nats/token (−0.036 to +0.046). The paired WikiText greedy-prefix change was −0.083 tokens (−0.193 to +0.026), and the hand-written change was +0.04 tokens (−0.17 to +0.25). This intervention did not establish a fidelity gain over corpus histories. In four splits the validated rollout checkpoint included second-half updates. One split kept the shared step-9 model in both arms. Teacher Top-1 remains below the 99% target.

The comparison reproduced the frozen baseline, first-12 validation history, selected short-horizon test IDs and ranks, and greedy traces exactly on every split. The rollout altered 162–164 of the 168 eligible input positions per split, so the result did not arise from negligible exposure to generated histories. Each arm matched all 870 cached/full choices internally. Max absolute cache/full logit discrepancy across the matched results was 4.12e−4. The rollout fit and intervention took 81.1–113.0 seconds per full trajectory under concurrent one-thread CPU load. [Raw token histories, validation traces and paired estimates](../evidence/p7-gpt2-fork-rollout).
