# Phase 7 GPT-2 Small baseline

Evaluate cold-start compression on the public GPT-2 Small checkpoint `openai-community/gpt2` at revision `607a30d783dfa663caf39e06633721c8d4cfcd7e` with Transformers 4.57.6. The 12-stage teacher is frozen. One six-stage control uses every second teacher block, and a six-call shared student averages teacher block groups of four into three blocks, each applied twice consecutively. Each pair shares all parameters, including attention and FFN, while the two instances use separate cache indices through the GPT-2 layer loop. Embeddings and final normalization are copied with a tied embedding/readout. No calibration or retraining is part of this baseline.

Five authored prompt groups of four prompts cover factual completion, narrative, instructions, code/numerical completion and general prose. For each model compare 12 greedy cached tokens against full-prefix recomputation along that same model's continuation. Report largest logit difference, agreement and cached tensor bytes. Separately measure exact common-prefix length against teacher generation. Measure KL and Top-1 over 12 teacher-forced steps so token contexts remain paired. Time used in the equivalence audit includes both cached and full recomputation and cannot be used as deployment latency. Prompt groups are fixed and are neither independent training seeds nor a representative language corpus.

To reproduce, install `transformers==4.57.6` and obtain `config.json`, `tokenizer.json`, `tokenizer_config.json`, and `model.safetensors` from the official Hugging Face repository at the pinned revision. Keep these files in one directory with the revision in `revision.txt`. Run:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_pilot runs/gpt2-source runs/gpt2-baseline.json
```

## Results

Cache-full greedy agreement was 240/240 for every model along its own continuations. Maximum absolute logit discrepancy was 4.58e−4 for the teacher, 1.83e−4 for untied6, and 1.03e−4 for shared6. All checks satisfied the combined absolute/relative tolerance. The six-call models both halved cached tensor bytes for the same prompt length. The shared model had 60,648,960 unique parameters versus 81,912,576 for the untied six-block control and 124,439,808 for the teacher. Weight sharing did not further reduce cache occupancy at a fixed number of calls.

Teacher-forced next-token agreement was 4.17% for untied6 and 0% for shared6. Their KL values averaged 3.81 and 6.06 nats per token respectively. In free greedy generation, the untied control immediately diverged on 19 of 20 prompts, and the shared model immediately diverged on all 20. A branch that numerically preserves its own cached computation can still differ drastically from the teacher. Neither zero-shot method provides useful teacher fidelity on this prompt set. A trained layer-local distillation control is needed before attributing these failures to the irreducible limitations of recurrent sharing.

The downloaded safetensors SHA-256 was `248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`. [Prompt-level results and summary](../evidence/p7-gpt2). To rebuild the summary run `python -m ard6.verify_gpt2 evidence/p7-gpt2/baseline.json`.
