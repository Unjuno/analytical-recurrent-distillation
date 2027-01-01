# Phase 6c

On Digits seeds 301–305 compare uniform interpolation, margin-weighted interpolation, interpolation toward the nearest training example of a different teacher class, and their combination. All four recurrent variants use the same initialization, updates, number of teacher queries and number of mixed inputs. The shallow control uses the Phase 6b budget. Weights are proportional to 1 + 4 exp(−margin/2), normalized within batch. Neighbors and margins use training inputs only. Checkpoints are selected on validation agreement. The Phase 6b gates apply to each seed and batch. New splits draw from the same finite Digits corpus.

## Results

All 120 CPU configurations were evaluated. At batch 128, uniform interpolation agreed on 98.62% of examples across seeds. Margin weighting reached 98.84%, nearest cross-class interpolation reached 98.40%, and the combination reached 98.53%. Margin weighting and cross-class interpolation each passed the joint criteria on one of five seeds at batch 128. No variant passed every seed. The mean improvement from weighting alone was 0.22 percentage points. The corpus is reused across splits and individual improvements can reflect sampling noise. Nearest neighbors in pixel space may cross unsupported regions. The results leave open whether the bottleneck is the training distribution or the capacity of the shared block.

[Measurements](../evidence/p6c/summary.csv) and [CPU timing plot](../evidence/p6c/speed.png).

## Width intervention

Repeat the same comparison at width 192 for recurrent variants while retaining 128-wide teachers and shallow controls. A wider random initialization and additional trainable features accompany the capacity change. The first 128 encoder and readout coordinates inherit the teacher weights, and the remaining coordinates retain random weights. Hidden MSE uses the first 128 coordinates and does not align hidden bases. At width 192, the affine depth is still five, while three recurrent calls cost 110592 MACs before input and output maps. The control check requires identical test labels and teacher and shallow logits.

At width 192, the best mean agreement was 98.93% for the combined intervention, with a minimum of 98.22%. Teacher and shallow predictions matched exactly across width runs. The width change helped some variants and hurt margin weighting alone. A second CPU timing pass preserves timing sensitivity evidence where the first pass showed large speed variation. Neither pass can resolve the failed agreement gate. Raw evidence is in [first pass](../evidence/p6c-wide) and [second pass](../evidence/p6c-wide-repeat).
