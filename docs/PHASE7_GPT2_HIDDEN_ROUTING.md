# Pre-projection hidden-state routing for GPT-2

Freeze the same six-call student and train a final-state affine residual correction plus a separate affine router. The router scores each final hidden vector with one dot product and intercept, then chooses whether to apply the full correction before the existing tied vocabulary head. All conditions run one vocabulary projection and six recurrent blocks. During inference the teacher supplies neither logits nor routing decisions. The router adds 769 parameters to the 590,592 residual parameters. It uses one width-768 dot product and one threshold comparison per token. A selected token gets an extra 768×768 affine correction; a protected token only uses the original projection. The experimental hook gathers and scatters selected hidden states. No wall-clock timing or peak-memory measurement is made.

For a finite threshold and routed fraction p, the router plus residual costs approximately d + p·d² MACs per token beyond the unchanged backbone and vocabulary head. Compared with d² for the fixed residual, the nominal break-even is p < 1 − 1/d, ignoring gathers, scatters, biases and memory effects. The always-off and always-on policies bypass the dot product.

For each of five seeds 2601–2605, split the 64 official training windows in half by their sampled order. Fit the residual on the first 32 windows and fit the router on the remaining 32. Generate signed labels +1 if fixed correction turns a teacher mismatch into a match, −1 if it breaks a match, and 0 otherwise. The affine router predicts these labels by centered ridge regression. Choose the residual ridge penalty by validation hidden-state MSE and the router penalty by its own validation label MSE on the same 12 official validation windows. Candidate router thresholds are the training-score 90th, 75th, 50th, 25th and 10th percentiles, plus always-off and always-on. Keep thresholds that preserve baseline validation Top-100 coverage, then maximize validation teacher Top-1, breaking ties by lower KL, fewer routed positions and listed order. Use the resulting rule without a teacher on 24 official test windows per seed.

The hypothesis is that the learned signed score selects helpful corrections more effectively than a generic confidence margin, while a pre-projection implementation avoids the duplicate head. A competing explanation is that the rare helpful/harmful labels are poorly predicted by a linear model. Both controls use exactly the same residual fit or disable it. Compare fixed and learned routing within this study. The previous margin study used 64 residual-fitting windows, so its absolute agreement is not a matched control. Test free generation on 24 WikiText prompts and five fixed hand-written examples as before.

```bash
for seed in 2601 2602 2603 2604 2605; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_hidden_routing \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
    runs/gpt2-hidden-routing-new "$seed"
done
python -m ard6.verify_gpt2_margin_routing \
  runs/gpt2-hidden-routing-new evidence/p7-gpt2-margin-routing --hidden
```

## Results

| Readout | Teacher Top-1 | Teacher Top-100 | WikiText mean greedy prefix | Hand-written mean greedy prefix | Routed corpus tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | 20.99% | 79.43% | 0.292 | 1.00 | 0% |
| Fixed correction | 25.52% | 80.47% | 0.383 | 0.56 | 100% |
| Hidden-state router | 22.55% | 79.58% | 0.333 | 0.88 | 29.01% |

The router reduced teacher Top-1 by 2.97 pp relative to fixed correction (descriptive paired 95% t interval −5.93 to −0.01 pp). Its Top-1 change relative to the frozen student was +1.56 pp (−1.28 to +4.41 pp). At the selected thresholds, the router retained 50 of 161 fixed-correction rescues and avoided 54 of 74 fixed-correction failures across 1,920 test decisions. Only 307 of 2,560 router-training labels represented a change in correctness (196 rescues, 111 failures). This label imbalance and the small number of training windows limit what can be inferred about a larger or differently trained router.

Mean greedy prefix relative to fixed correction changed by −0.05 tokens (−0.19 to +0.09) on WikiText and +0.32 (+0.04 to +0.60) on the five hand-written prompts. The hand-written interval reflects variation across fits on the same prompts. Teacher KL was 2.209 routed versus 2.026 fixed and 2.293 frozen. Teacher Top-1 stayed below 99%. No test set matched the fixed student's corpus agreement under the selected router.

All five rules selected finite thresholds. The corpus route fraction ranged from 6.51% to 68.23%. At the mean 29.01% selection rate, the dot product plus selective affine correction uses about 29.14% of the dense MACs of applying the fixed affine correction everywhere. This comparison concerns the correction only. The six blocks and the tied vocabulary projection are still executed. All 870 cached/full Top-1 comparisons agreed within each arm and maximum absolute discrepancy was 1.22e−4. No exact test window repeated across runs. One test window overlapped the preceding margin study's test data. The single-projection hook was also checked on a synthetic batch with an invocation counter. [Raw trials, selected masks and paired summaries](../evidence/p7-gpt2-hidden-routing).
