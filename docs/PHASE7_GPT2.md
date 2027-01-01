# Phase 7 GPT-2 Small baseline

Evaluate cold-start compression on the public GPT-2 Small checkpoint `openai-community/gpt2` at revision `607a30d783dfa663caf39e06633721c8d4cfcd7e` with Transformers 4.57.6. The 12-stage teacher is frozen. One six-stage control uses every second teacher block, and a six-call shared student averages teacher block groups of four into three blocks, each applied twice consecutively. Each pair shares all parameters, including attention and FFN, while the two instances use separate cache indices through the GPT-2 layer loop. Embeddings and final normalization are copied with a tied embedding/readout. No calibration or retraining is part of this baseline.

Five authored prompt groups of four prompts cover factual completion, narrative, instructions, code/numerical completion and general prose. For each model compare 12 greedy cached tokens against full-prefix recomputation along that same model's continuation. Report largest logit difference, agreement and cached tensor bytes. Separately measure exact common-prefix length against teacher generation. Measure KL and Top-1 over 12 teacher-forced steps so token contexts remain paired. Time used in the equivalence audit includes both cached and full recomputation and cannot be used as deployment latency. Prompt groups are fixed and are neither independent training seeds nor a representative language corpus.

To reproduce, install `transformers==4.57.6` and obtain `config.json`, `tokenizer.json`, `tokenizer_config.json`, and `model.safetensors` from the official Hugging Face repository at the pinned revision. Keep these files in one directory with the revision in `revision.txt`. Run:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_pilot runs/gpt2-source runs/gpt2-baseline.json
```
