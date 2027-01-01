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
