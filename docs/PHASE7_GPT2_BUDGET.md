# GPT-2 end-to-end update budget

Test whether the anchored six-call student's limited continuation budget was responsible for its low teacher fidelity. Hold architecture, initialization, corpus windows, batch order, optimizer and hard/soft mixture fixed. Extend global updates from 12 to 48 for each of the same five seeds. Run the same local fitting first. Confirm the validation trajectory through update 12 exactly matches the short run within numeric tolerance, and that local test predictions match. Re-select by validation temperature-two KL over steps 0, 4, …, 48. No test data inform selection. This probes optimization on fixed small data, not the effect of a larger training corpus.

Address cache support beyond the prior tokenwise checks by reloading the trained seed-1701 student and comparing cached four-token append with full-prefix recomputation after 16, 64 and 128 prior tokens. Test four sampled official test windows at each length and compare the 12-block teacher for cache capacity. Each recurrent invocation owns a separate cache position, although some parameters are shared. These four-token appends are teacher-forced cache checks, with the free-generation divergence evaluated separately on the prior prompt suite.

```bash
for seed in 1701 1702 1703 1704 1705; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_choice \
    runs/gpt2-source runs/wikitext2 runs/gpt2-budget-new "$seed" --calls 6 --anchored --steps 48
done
# Save the folded seed-1701 checkpoint for cache auditing.
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.gpt2_choice \
  runs/gpt2-source runs/wikitext2 runs/gpt2-budget-weights 1701 --calls 6 --anchored --steps 48 \
  --weights runs/gpt2-budget/1701-anchor6-48.pt
```

[Source hashes](PHASE7_GPT2_DISTILL.md) and [matched 12-step control](PHASE7_GPT2_ANCHOR6.md).

## Held-out fidelity

All five rebuilt local controls reproduced the previous Top-1 IDs. Their full validation histories through update 12 also matched the previous run within tolerance. The extended runs selected updates 40–48 by validation KL.

| Six-call anchored student | Teacher Top-1 | NLL (nats/token) | Teacher KL (nats/token) | Mean matching greedy prefix |
|---|---:|---:|---:|---:|
| 12-update budget | 17.50% | 7.90 | 2.92 | 0.44 |
| 48-update budget | 23.80% | 7.47 | 2.36 | 0.64 |

Agreement improved in all five matched seeds. The mean paired effect was +6.30 pp (descriptive 95% interval +1.88 to +10.72). Paired NLL fell by 0.44 nats/token and KL by 0.56. Greedy matching-prefix length increased by 0.20 tokens, with a paired interval of −0.19 to +0.59. Cached/full Top-1 remained identical for all 200 evaluated generated tokens. Thus a longer budget improved teacher-forced fidelity under this small fixed data regime. It did not preserve free generation. The result does not establish the impact of increasing data coverage or more compute after 48 updates. Both versions use exactly 67,736,832 deployed parameters and six block calls. This experiment did not repeat deployment latency measurement.

![Five validation trajectories](../evidence/p7-gpt2-budget/validation.png)

[Raw runs and paired intervals](../evidence/p7-gpt2-budget).

## Four-token cache appends

At all three context lengths, both student checkpoints and the teacher reproduced the full-prefix logits exactly for all 48 appended positions per model. At a prefix of 128 plus four appended positions and batch four, cache tensors occupied 38,928,384 bytes for the teacher and 19,464,192 for either student. Each student retained six distinct key and value storage slots. The longest greedy teacher match of the extended student was two tokens. Cache correctness therefore coexists with substantial behavioral divergence.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ard6.check_gpt2_chunks \
  runs/gpt2-source runs/wikitext2 runs/gpt2-budget/1701-anchor6-48.pt \
  runs/gpt2-budget-new/cache-append-48.json
python -m ard6.verify_gpt2_budget evidence/p7-gpt2-budget evidence/p7-gpt2-anchor6
```
