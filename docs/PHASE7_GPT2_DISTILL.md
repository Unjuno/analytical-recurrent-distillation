# GPT-2 stage-local low-rank distillation

Use the pinned GPT-2 teacher from the initial pilot and the official WikiText-2 raw train, validation and test Parquet files at dataset revision `b08601e04326c79dfdd32d625aee71d232d685c3`. Seeds 1701–1705 sample 32 train, 8 validation and 24 test windows of 17 tokens each, one per qualifying article line. Train on the first 16 tokens of each train window and score all 16 next-token targets of each test window. The official splits isolate usage, but overlap across seeds within a split and the small sample limit generalization.

Compare six untied stages initialized from three duplicated group averages with six stages using the same three group averages as tied pairs. Both start with identical numeric parameters and share the same frozen embeddings and final normalization. The teacher provides raw residual stream states at boundaries 0, 2, 4, 6, 8, 10 and 12. Each pair sees the teacher's input at its group entry. It matches both intermediate and final teacher targets via averaged scale-normalized MSE. This local procedure does not train on states produced by earlier student groups. Apply rank-16 factors to query/key/value, attention output, FFN expansion and FFN contraction matrices. Optimize factors only with AdamW at 0.003 and batch four for 24 updates per group. Each group selects the lowest local MSE on held-out validation examples from updates 0, 4, …, 24. Untied stages have twice as many trainable factor parameters as tied pairs and the same examples and update count. Fold factors into the existing matrices and check the folded output against the factorized pair.

Report held-out teacher Top-1, next-token NLL and KL before and after fitting. For five fixed prompts, compare eight greedy tokens against teacher continuation and verify the cached and full-prefix outputs along each model's own continuation. These prompts overlap the prior diagnostic suite and are excluded from fitting. The cache test uses separate indices per application of each tied block. Training-time and generation-audit seconds are distinct from deployment latency.

```bash
python -m pip install transformers==4.57.6 pyarrow==27.0.0
for seed in 1701 1702 1703 1704 1705; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_distill \
    runs/gpt2-source runs/wikitext2 runs/gpt2-distill-new "$seed"
done
```

The GPT-2 source files follow [the pinned baseline](PHASE7_GPT2.md). Place the three WikiText-2 files under `runs/wikitext2` as `train.parquet`, `validation.parquet` and `test.parquet`. Obtain them from `Salesforce/wikitext` under `wikitext-2-raw-v1` at the stated revision.

Rebuild the tables using `python -m ard6.verify_gpt2_distill evidence/p7-gpt2-distill`. SHA-256 checksums of the Parquet files used here:

| Split | SHA-256 |
|---|---|
| Train | `e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7` |
| Validation | `204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c` |
| Test | `5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91` |

## Results

Both students started with identical test predictions and 0% teacher Top-1 agreement. Local validation improved in all 30 fitted pairs and selected a nonzero update in every case. On held-out tokens, the trained untied model reached 8.33% agreement and the shared model 10.52%. The paired shared-minus-untied difference was +2.19 pp with a descriptive 95% t interval of −1.48 to +5.86 pp. Token NLL fell from 11.11 to 8.59 nats for untied and 8.88 for shared. The teacher NLL was 5.43. Teacher-to-student KL fell from 6.14 to 3.66 and 3.97 nats, respectively. The shared variant uses 60,648,960 deployed parameters versus 81,912,576 in the depth-matched untied control. Although its mean Top-1 fidelity was slightly higher, both NLL and KL were worse than the untied variant.

Each model's cached argmax matched its own full-prefix argmax at all 200 evaluated steps across seeds and prompts. The maximum logit difference was 1.60e−4 for untied and 1.53e−4 for shared. The mean matched prefix against teacher generation was 0.20 tokens for untied and 0.40 for shared, out of eight. The longest prefixes were one and two tokens. Correct caches and reduced local state loss therefore did not yield usable teacher fidelity. The comparison leaves open whether optimizing with actual upstream student states and end-to-end teacher targets can close the remaining distribution shift. Deployment latency and peak memory for the trained GPT-2 students remain unmeasured.

The recorded seed count is five. The one-update smoke check at seed 1700 is retained separately and excluded from the results. The wall times include contention from concurrent training.

![Paired changes in held-out metrics](../evidence/p7-gpt2-distill/paired.png)

[All raw trials and summary](../evidence/p7-gpt2-distill).
