# Phase 7 Transformer FFN pilot

A six-token synthetic retrieval task tests transport of shared feed-forward computation after attention. The final token indexes one of five preceding positions modulo five. The target is the token at that position. The dataset draws unique encoded sequences and partitions them before fitting. Seeds 1501–1505 use 8192 train, 1024 validation, and 1024 test sequences each. Sequence pools can overlap across seeds. No language modeling claim follows from this task.

The model embeds tokens and positions, then uses a residual four-head attention layer followed by LayerNorm. Only the final token representation reaches the FFNs. The teacher uses eight distinct residual pre-norm FFNs. Compare three untied FFNs and three calls to a shared FFN, both initialized with the teacher's attention and readout. The attention front end is frozen during distillation. Each FFN has widths 32, 64 and 32 with GELU. Students use the same temperature-2 logit objective and hard teacher-label term. The teacher selects by validation labels and students by validation agreement. This first pilot measures whether compression can preserve functional behavior while leaving attention unchanged. It records classification and model size, not performance measurements. The shared student needs its own resource benchmark before a deployment conclusion.

```bash
for seed in 1501 1502 1503 1504 1505; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.transformer_ffn runs/ffn-new "$seed"
done
```
