# GPT-2 student-history calibration of the final block

Test whether exposing the foldable final-block adapters and final LayerNorm to the starting student's own greedy histories improves free-generation fidelity. Reuse the same seed-1701 checkpoint and five paired splits from [final-block calibration](PHASE7_GPT2_FINAL_BLOCK.md). For each training window, keep the first nine tokens and replace the eight-token suffix with a greedy continuation from the frozen initial student. Query the teacher on the resulting histories offline. The final token is excluded from the training input in both conditions, leaving sixteen context positions. The update count, batch sampler, rank, objective, corpus validation KL selection and deployed graph remain identical. The rollout condition adds a one-time generation pass.

The primary outcome is the paired change in matching greedy prefix on the same five held-out prompts, with teacher-forced corpus agreement, KL and NLL as separate outcomes. A gain in context coverage could improve free generation. Alternatively, replacing suffixes with starting-student tokens may remove useful corpus coverage without teaching the updated model to resolve its first divergent decision. The repeated prompts and single checkpoint limit generalization.

```bash
for seed in 1901 1902 1903 1904 1905; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_final_block \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
    runs/gpt2-final-rollout-new "$seed" --student-rollout
done
python -m ard6.verify_gpt2_final_rollout \
  runs/gpt2-final-rollout-new evidence/p7-gpt2-final-block
```

## Results

| Training histories | Corpus Top-1 | Corpus NLL | Teacher KL | First greedy token match | Mean matching prefix |
| --- | ---: | ---: | ---: | ---: | ---: |
| Corpus | 25.57% | 7.151 | 2.035 | 36% | 0.36 |
| Student | 23.23% | 7.209 | 2.071 | 48% | 0.56 |

Mean greedy prefix increased by 0.20 tokens (descriptive paired 95% t interval −0.30 to +0.70, median paired change zero). First-token agreement increased by 12 pp (−25.66 to +49.66 pp). No run matched more than two generated tokens. Corpus teacher Top-1 fell by 2.34 pp (−5.97 to +1.29). NLL rose by 0.058 nats/token (−0.013 to +0.128), and teacher KL rose by 0.037 nats/token (+0.017 to +0.056), worsening in every split. The experiment does not establish a generation improvement, and the 99% agreement target remains unmet.

The 32 training windows contained 213–219 altered input positions out of 224 eligible suffix positions per split. The verifier confirmed matching starting checkpoint, source window hashes and step-zero validation values. All 150 cached/full Top-1 comparisons agreed within each arm. The largest joint-rollout cache/full logit difference was 2.06e−4. The CPU fit took 58.5–65.3 seconds per run with concurrent one-thread jobs on the same software and hardware as the control. Fit time excludes preparing rollout tokens and teacher logits. Deployment timing was not repeated.

![Paired corpus and greedy generation outcomes](../evidence/p7-gpt2-final-rollout/paired.png)

[Trial records and paired summaries](../evidence/p7-gpt2-final-rollout).
