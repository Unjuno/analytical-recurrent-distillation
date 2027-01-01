# Phase 6k

Replicate average initialization against random initialization on Digits seeds 1101–1105. Cross both initializations with updating or freezing the inherited input and output layers. The frozen arms train only the shared block. All arms have an identical inference graph, match translation batches, teacher queries and training updates, and use held-out validation agreement for checkpoint selection. Report all four paired deployment batch sizes and retain every result. Frozen layers still count toward deployed parameters and storage. Their training backward computation can differ.

The hypothesis is that averaged weights start closer to the teacher and benefit from retaining its input and output maps. The competing hypothesis is that the maps require joint adaptation to compensate for the reduced depth. The arithmetic average may also simply change optimization variance over splits. The five splits reuse the finite corpus, and intervals are descriptive.
