# Phase 7 Transformer FFN pilot

A six-token synthetic retrieval task tests transport of shared feed-forward computation after attention. The final token indexes one of five preceding positions modulo five. The target is the token at that position. The dataset draws unique encoded sequences and partitions them before fitting. Seeds 1501–1505 use 8192 train, 1024 validation, and 1024 test sequences each. Sequence pools can overlap across seeds. No language modeling claim follows from this task.

The model embeds tokens and positions, then uses a residual four-head attention layer followed by LayerNorm. Only the final token representation reaches the FFNs. The teacher uses eight distinct residual pre-norm FFNs. Compare three untied FFNs and three calls to a shared FFN, both initialized with the teacher's attention and readout. The attention front end is frozen during distillation. Each FFN has widths 32, 64 and 32 with GELU. Students use the same temperature-2 logit objective and hard teacher-label term. The teacher selects by validation labels and students by validation agreement. This first pilot measures whether compression can preserve functional behavior while leaving attention unchanged. It records classification and model size, not performance measurements. The shared student needs its own resource benchmark before a deployment conclusion.

```bash
for seed in 1501 1502 1503 1504 1505; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.transformer_ffn runs/ffn-new "$seed"
done
```

## Pilot result

The teacher averaged 99.98% test accuracy. Both students made identical Top-1 decisions to their teacher on all 5,120 held-out sequences (counted across splits). The shared model uses 9,256 parameters against 39,048 for the teacher and 17,768 for the depth-matched untied student. The FFN count on the sequential path fell from eight to three. The full graph also contains attention, normalization and a readout, so this factor does not describe end-to-end depth. Mean teacher-to-student KL was 0.000569 nats for shared and 0.000435 for untied. Tiny negative teacher self-KL comes from floating point rounding.

This deliberately accessible retrieval task permits the attention front end to solve much of the problem, and a simpler out-of-scope model could potentially match it. The result tests successful transfer on this specific synthetic setup. It does not establish a result on interleaved attention/FFNs or a language model. No latency, peak memory or KV behavior was tested. The next evaluation needs end-to-end resource measurement and a harder or interleaved contextual benchmark before claims about attention compression.

Verify with `python -m ard6.verify_ffn evidence/p7-ffn`. [Raw logits, metrics and validation histories](../evidence/p7-ffn).

## End-to-end CPU measurement protocol

Recreate the same checkpoints and require the restored test logits to match the pilot. Compare each model at batch sizes 1, 8, 32 and 128, with sequence length six and single-threaded CPU inference. Warm up each model ten times. For each of 61 rounds, rotate execution order and record the mean time over eight invocations. The comparison uses seed-level medians. Model tensors, serialized bytes and dispatch-observed temporary tensor storage are counted. The peak estimate excludes opaque backend workspace, allocator overhead and input storage. Backend native attention may obscure intermediate allocations. Report mean, median, range and descriptive 95% intervals across the five seeds.

Affine depth counts QKV as a parallel projection, one attention output projection, two projections per FFN and the classification readout. Product depth additionally counts query-key scores and attention-value multiplication. Both exclude pointwise functions, normalization and softmax. The teacher therefore has 19 affine stages and 21 product stages, while the students have 9 and 11. These are graph-level counts. Measured inference includes the full implementation.

```bash
for seed in 1501 1502 1503 1504 1505; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.transformer_ffn runs/ffn-fit "$seed" --checkpoints runs/ffn-checkpoints
done
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.bench_ffn runs/ffn-checkpoints evidence/p7-ffn runs/ffn-bench
```

## CPU benchmark result

The five regenerated checkpoints reproduced the pilot logits within 1e−6 absolute and 1e−5 relative tolerance. The 60 paired configurations show that the shared FFN is faster than the teacher on every measured seed and batch. Mean paired speedup is 2.13×, 1.93×, 1.60× and 1.31× for batches 1, 8, 32 and 128. Ratios of estimated peak tensor bytes are 0.25, 0.32, 0.48 and 0.74. The shared checkpoint is 42,419 bytes. Affine depth falls by 52.6%, while depth counting attention score and value products falls by 47.6%. The latter is short of 50%. A fixed attention path accounts for part of this residual depth, motivating the staged attention probe.

[All timing samples, definitions and paired summaries](../evidence/p7-ffn-bench).
