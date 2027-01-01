# GPT-2 training-time adapter rank

Compare rank-16 and rank-64 low-rank corrections on the same 5+5 anchored GPT-2 student with six calls. Keep the two teacher spans, embeddings, sampled windows, optimizer family and learning rates, number of stages and updates (24 per local pair and 48 end-to-end), and validation selection fixed. Increase the rank in both adaptation phases. Initialize the left factor with standard deviation 0.02 times the square root of 16 divided by rank, with the right factor initially zero. This normalizes the expected summed squared left-factor entries over rank, but does not guarantee equal update behavior. The change tests higher training-time capacity under that initialization rule. Both sides deploy a folded correction inside the original dense matrix, without new weights, kernels or caches. Training parameter count and compute increase.

The hypothesis is that the local and final distillation losses require corrections of higher rank. The alternative is that compression depth or supervision, rather than rank capacity, is the bottleneck. Compare the five teacher-forced and generation outcomes against the existing 48-step rank-16 run. Verify the actual saved rank-64 seed-1701 checkpoint reproduces all original test IDs, and compare the two reloaded seed-1701 checkpoints on exact-disjoint alternate windows. The latter varies evaluation windows only. Resource benchmarks are not repeated for this unchanged deployment topology.

```bash
for seed in 1701 1702 1703 1704 1705; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_choice \
    runs/gpt2-source runs/wikitext2 runs/gpt2-rank-new "$seed" \
    --calls 6 --anchored --steps 48 --adapter-rank 64
done
```

Regenerate the measured seed-1701 weights with `--weights runs/gpt2-adapter-rank/1701-rank64.pt` in a fresh output directory. Verify the paired and reload results with:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.verify_gpt2_asymmetric \
  evidence/p7-gpt2-adapter-rank evidence/p7-gpt2-budget --rank-study --reload \
  runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
  runs/gpt2-adapter-rank/1701-rank64.pt
```

[Source hashes](PHASE7_GPT2_DISTILL.md) and [rank-16 control](PHASE7_GPT2_BUDGET.md).

For a separate diagnostic, compute the singular values of the folded weight change relative to the common teacher-averaged initialization. A single adapter matrix has rank at most r, and the sum of local and global adapter changes has rank at most 2r before floating-point rounding. Report the fraction of squared singular-value energy beyond direction 32 and the number of directions needed to explain 90% of the update for the eight distinct adapted matrices. This describes the seed-1701 learned parameter update and does not measure activation-space fidelity on its own.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.check_gpt2_rank \
  runs/gpt2-source runs/gpt2-budget/1701-anchor6-48.pt \
  runs/gpt2-adapter-rank/1701-rank64.pt evidence/p7-gpt2-adapter-rank/folded-spectrum.csv
```

## Results

| Training rank | Teacher Top-1 | Teacher KL (nats/token) | Next-token NLL | Mean greedy prefix |
|---|---:|---:|---:|---:|
| 16 | 23.80% | 2.356 | 7.465 | 0.64 |
| 64 | 23.18% | 2.541 | 7.571 | 0.72 |

Three of five seeds improved agreement, but seed 1702 fell from 22.66% to 13.54%. The paired mean change was −0.625 pp (descriptive 95% interval −6.82 to +5.57). KL, NLL and free-generation differences also had intervals crossing zero. Both model families matched all 200 cache/full internal Top-1 comparisons. Greedy sequences still followed the teacher for only a small fraction of the eight-token horizon. No inference timing was repeated.

The two saved seed-1701 checkpoints reproduced all original test Top-1 IDs. On alternate exact-disjoint test windows, the rank-64 checkpoint had 22.71% agreement versus 20.21% at rank 16 and lower NLL and KL, consistent with its improvement on the original seed-1701 test. These input-set comparisons do not measure retraining variance.

The seed-1701 matrix audit found seven of eight rank-64 folded updates contained at least 90% of squared singular-value energy in one direction. The remaining matrix needed two directions. The largest energy fraction beyond direction 32 was 0.054%. Rank 16 also gave concentrated folded changes (one or two directions explaining 90%). This suggests that the extra nominal capacity was not used broadly under the tested objective and budget, even though the update norm changed. Low energy alone does not show that removing tail directions preserves token decisions.

[Raw runs, paired metrics, alternate windows and matrix spectra](../evidence/p7-gpt2-adapter-rank).
