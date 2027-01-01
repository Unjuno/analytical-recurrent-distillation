# Pre-projection hidden-state routing for GPT-2

Freeze the same six-call student and train a final-state affine residual correction plus a separate affine router. The router scores each final hidden vector with one dot product and intercept, then chooses whether to apply the full correction before the existing tied vocabulary head. All conditions run one vocabulary projection and six recurrent blocks. During inference the teacher supplies neither logits nor routing decisions. The router adds 769 parameters to the 590,592 residual parameters. It uses one width-768 dot product and one threshold comparison per token. A selected token gets an extra 768×768 affine correction; a protected token only uses the original projection. The experimental hook gathers and scatters selected hidden states. No wall-clock timing or peak-memory measurement is made.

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
