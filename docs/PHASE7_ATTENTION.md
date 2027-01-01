# Phase 7 causal attention pilot

Compare four untied causal attention stages with two untied stages and two calls to shared attention. The task is six-token retrieval with unique sequences within each partition of seeds 1601–1605. The teacher trains end to end. Students inherit and freeze the token and positional embeddings, single FFN and classifier. They only train the attention stages with the existing temperature-two distillation objective. The untied two-stage control distinguishes depth reduction from weight sharing. This task is synthetic. It tests whether the behavior of shallow causal attention transfers under sharing before taking on the language model.

The same attention projection can run at two stages, but each stage observes different hidden states. Cache keys and values separately for each stage. Compare all token logits from full causal execution and tokenwise cached execution on every test sequence, with absolute tolerance 3e−5 and relative tolerance 1e−5. Also record greedy agreement, maximum logit error, cache bytes per sequence and model fidelity. No teacher is queried during student inference. The test covers single tokens and equal-length unpadded prefixes. It does not measure generation drift against a language model or multi-token cache append.

```bash
for seed in 1601 1602 1603 1604 1605; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.transformer_attention runs/attention-new "$seed"
done
```

## Results

All three models achieved 100% accuracy and teacher agreement on all five 1024-example test splits. Across all token positions, cached and full causal Top-1 matched exactly. Maximum absolute logit error across all three models was 2.86e−6. At six tokens, the teacher cache is 6144 bytes per sequence. Both two-stage students use 3072 bytes per sequence. Sharing reduces unique weights from 13,544 in the two-stage untied control to 9256, while both still require a separate cache for each stage.

A separate single-threaded CPU run timed prefill and one cached decode against the same five-token prefix, interleaving model and operation order. Each batch used ten warmups and 41 groups of four invocations. Shared-model prefill speedups averaged 1.72×, 1.85×, 1.94× and 1.86× at batch 1, 8, 32 and 128, respectively. Cached decode averaged 1.83×, 1.87×, 1.95× and 1.86×. These synthetic latency measurements do not include tokenizer, scheduler or variable-length cache management. Cache bytes are counted directly. Process peak memory was not measured.

```bash
python -m ard6.verify_attention evidence/p7-attention
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.bench_attention evidence/p7-attention
```

[Checkpoints, raw output, cache audit, and timing samples](../evidence/p7-attention).
