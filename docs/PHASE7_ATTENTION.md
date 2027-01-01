# Phase 7 causal attention pilot

Compare four untied causal attention stages with two untied stages and two calls to shared attention. The task is six-token retrieval with unique sequences within each partition of seeds 1601–1605. The teacher trains end to end. Students inherit and freeze the token and positional embeddings, single FFN and classifier. They only train the attention stages with the existing temperature-two distillation objective. The untied two-stage control distinguishes depth reduction from weight sharing. This task is synthetic. It tests whether the behavior of shallow causal attention transfers under sharing before taking on the language model.

The same attention projection can run at two stages, but each stage observes different hidden states. Cache keys and values separately for each stage. Compare all token logits from full causal execution and tokenwise cached execution on every test sequence, with absolute tolerance 3e−5 and relative tolerance 1e−5. Also record greedy agreement, maximum logit error, cache bytes per sequence and model fidelity. No teacher is queried during student inference. The test covers single tokens and equal-length unpadded prefixes. It does not measure generation drift against a language model or multi-token cache append.

```bash
for seed in 1601 1602 1603 1604 1605; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.transformer_attention runs/attention-new "$seed"
done
```
