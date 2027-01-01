# Reproducibility

Archived experiment directories include their original files, measurements, and model weights. Some checkpoints are identical across phases and Git deduplicates identical blobs. The original pre-loop digits archive was not locatable during the import; its code was reconstructed from the original conversation and its result file rerun, explicitly recorded as such.

## Environment

Historical measurements were collected on single-threaded AMD EPYC 9V74 CPU containers reporting approximately 2.596 GHz. The smaller pilots used NumPy FP64; later experiments used PyTorch 2.16.0+cpu (as reported by those environments), NumPy 2.3.5, and scikit-learn 1.8.0. The Phase 1/2 fit scripts may use FP64 analysis with FP32 deployment. The PyTorch requirement is a compatible range; if the historical build is not distributable, record the actual installed version rather than substituting an unverified pin. Timing is host-dependent. No historical GPU timing is available.

## Verify existing evidence

Run `python tools/audit_archive.py` and `python tools/build_benchmarks.py` from the repository root after installing requirements-audit.txt. These scripts validate recorded predictions against CSV counts and generate tables using archived measurements. Neither is an independent retraining run.

## Rerun (in disposable working directories)

| Directory | Commands in that directory |
|---|---|
| pilot_digits | python dense.py > results.csv |
| pilot_depth | python depth.py > scores.csv; python summarize.py |
| phase01_recurrent | python run.py > progress.log; python run_staged.py > staged.log; python symbolic.py; python audit.py; python summarize.py; python oracle.py |
| phase02_extraction | python train.py; python eval.py; python summary.py; python refine.py |
| phase03_projection | python train.py; python evaluate.py; python check.py; python fair.py |
| phase04_nonlinear | python experiment.py; python audit.py; python summary.py |
| phase05_dynamic_routing | python test.py; python summary.py |

Copy each directory outside the repository archival tree before running. Phase 4 training skips already present checkpoint paths. Phase 5 reuses Phase 4 teacher and fixed-routing checkpoint files included in its own directory. Phase 2 and Phase 5 summary scripts assume historical inputs. Test splits are regenerated from seeds; evidence files record the actual outputs. No model in the archive was trained with user data or fetched external model weights.

## Paired replication and Phase 6

Use Python 3.12 at the repository root. The recorded CPU build is torch 2.16.0+cpu. Use a compatible release if unavailable and document deviations. The analysis figure used matplotlib 3.10.8. Reserve an idle CPU for timing.

```bash
python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
bash tools/replay.sh runs/replay
python -m ard6.train runs/new
python -m ard6.bench runs/new runs/measure
python -m ard6.report runs/measure
python -m unittest discover -s tests
python -m ard6.check
```

Use fresh paths. Replay logs include the pilot CSV on stdout. Review logs for failures. The unittest suite checks committed evidence. To check new Phase 6 output use the report command on that directory. The training command regenerates 15 checkpoint tuples (models, incremental stage seconds, held-out inputs and labels, gain indices). For example, after training:

```python
import torch
from ard6.model import run
models, _, x, _, _ = torch.load("runs/new/digits-101.pt", weights_only=True)
torch.save(models["compose"], "runs/student.pt")
print(run(torch.load("runs/student.pt", weights_only=True), x[:8]))
```

The student dictionary contains its own input layer and readout. Teacher inference is used offline for fitting, gain selection and evaluation. See [protocol and results](PHASE6.md) and [environment](../evidence/p6/environment.json). Earlier short pilots and Oracle rows are historical diagnostics only.

## Phase 6b

Use the same CPU dependencies as Phase 6. Start with two unused paths. Commands below are sequential. The recorded run trained one process per task concurrently, then benchmarked serially after all workers finished. Training wall times include contention.

```bash
for task in digits shell spiral; do
  python -m ard6.deep runs/deep-new "$task" || exit 1
done
python -m ard6.bench runs/deep-new runs/deep-measure
python -m ard6.report runs/deep-measure
python -m ard6.verify_deep runs/deep-measure
python -m ard6.check
```

A checkpoint contains model dictionaries, training seconds, test inputs, test labels and validation count histories. For standalone deployment save only the desired model dictionary, then call `ard6.deep.forward(model, x)`. Each validation history entry holds two counts, agreement then accuracy, with accuracy in both fields for teachers. The first lexicographic maximum is retained. Run the report and verification commands on evidence/p6b to reproduce the tables without training.

To regenerate the post hoc margin diagnostics, run `python -m ard6.margins evidence/p6b`.

## Phase 6c

```bash
python -m ard6.deep runs/boundary-new digits --boundary
python -m ard6.bench runs/boundary-new runs/boundary-measure
python -m ard6.report runs/boundary-measure
```

For the width intervention, pass `--wide` in addition to `--boundary` and use new paths. Use `python -m ard6.verify_width evidence/p6c evidence/p6c-wide` to verify the fixed controls. Repeat only bench and report with a different output path to reproduce the timing sensitivity check.

## Phase 6d

```bash
python -m ard6.deep runs/bisect-new digits --bisect
python -m ard6.bench runs/bisect-new runs/bisect-measure
python -m ard6.report runs/bisect-measure
python -m ard6.verify_segment runs/bisect-new runs/bisect-measure/margins.csv
```

## Phase 6e

```bash
python -m ard6.deep runs/mixture-new digits --mixture
python -m ard6.bench runs/mixture-new runs/mixture-measure
python -m ard6.report runs/mixture-measure
python -m ard6.segment_summary runs/mixture-measure
```

## Phase 6f

```bash
python -m ard6.deep runs/local-new digits --local
python -m ard6.bench runs/local-new runs/local-measure
python -m ard6.report runs/local-measure
python -m ard6.segment_summary runs/local-measure
```

## Phase 6g

```bash
python -m ard6.deep runs/hybrid-new digits --hybrid
python -m ard6.bench runs/hybrid-new runs/hybrid-measure
python -m ard6.report runs/hybrid-measure
python -m ard6.segment_summary runs/hybrid-measure
```

## Phase 6h

```bash
python -m ard6.deep runs/trajectory-new digits --trajectory
python -m ard6.bench runs/trajectory-new runs/trajectory-measure
python -m ard6.report runs/trajectory-measure
python -m ard6.segment_summary runs/trajectory-measure
```

## Phase 6i

```bash
python -m ard6.deep runs/anneal-new digits --anneal
python -m ard6.bench runs/anneal-new runs/anneal-measure
python -m ard6.report runs/anneal-measure
python -m ard6.segment_summary runs/anneal-measure
```

## Phase 6j

```bash
python -m ard6.deep runs/fitted-new digits --fitted
python -m ard6.bench runs/fitted-new runs/fitted-measure
python -m ard6.report runs/fitted-measure
python -m ard6.segment_summary runs/fitted-measure
python -m ard6.verify_init runs/fitted-new runs/fitted-measure/initial.csv
```

## Phase 6k

```bash
python -m ard6.deep runs/freeze-new digits --freeze
python -m ard6.bench runs/freeze-new runs/freeze-measure
python -m ard6.report runs/freeze-measure
python -m ard6.segment_summary runs/freeze-measure
```

## Phase 6l

```bash
python -m ard6.deep runs/step-bias-new digits --step-bias
python -m ard6.bench runs/step-bias-new runs/step-bias-measure
python -m ard6.report runs/step-bias-measure
python -m ard6.segment_summary runs/step-bias-measure
python -m ard6.check
```

## Phase 6m

```bash
python -m ard6.deep runs/ranking-new digits --ranking
python -m ard6.bench runs/ranking-new runs/ranking-measure
python -m ard6.report runs/ranking-measure
python -m ard6.segment_summary runs/ranking-measure
python -m ard6.ranking_errors runs/ranking-measure
```

## Phase 6n

```bash
python -m ard6.calibrate runs/calibration-new
python -m ard6.bench runs/calibration-new runs/calibration-measure
python -m ard6.report runs/calibration-measure
python -m ard6.segment_summary runs/calibration-measure
```

## Phase 7 Transformer and GPT-2

Follow the [FFN](PHASE7_FFN.md) and [Attention](PHASE7_ATTENTION.md) pilot protocols for synthetic retrieval. For GPT-2, start with the [pinned source and dataset](PHASE7_GPT2_DISTILL.md) and reconstruct the [frozen six-call checkpoint](PHASE7_GPT2_BUDGET.md). The [latest readout experiment](PHASE7_GPT2_STABLE_READOUT.md) lists its training and audit commands. The [research log](RESEARCH_LOG.md) links individual trial archives and reports which fidelity and resource targets were tested.
