# UNI 10-cancer five-fold queue — interim snapshot (2026-12-12)

This file records the **partial** results of the queue started 2026-12-10 in
`/data1/decur_runs/HISTOOMICS_10CANCER_5FOLD_20261210/`.
Source commit `c41391b`. Protocol: 20 epochs MIIB self-supervised pretraining
(patch budget 4096, seed 3) → frozen encoder → 15 epochs four-CLS linear
survival head, DSS endpoint, RNA scaling `clamp`, patient batch size 8.

Metrics are the epoch-15 validation Harrell C-index and discrete NLL, taken
verbatim from `summary.csv` / each `report.json`.

## Completed at snapshot time

| cancer | folds | mean C | sd C | mean NLL |
|---|---|---|---|---|
| kirc | 5 | 0.6735 | 0.0855 | 0.7200 |
| blca | 5 | 0.5726 | 0.0846 | 1.0985 |
| brca | 5 | 0.5379 | 0.0688 | 0.3676 |
| coadread | 5 | 0.5175 | 0.0952 | 0.6052 |
| luad | 4 | 0.5057 | 0.0303 | 0.8777 |
| hnsc | 5 | 0.4808 | 0.0759 | 1.0714 |

## Per-fold C-index

| cancer | f0 | f1 | f2 | f3 | f4 |
|---|---|---|---|---|---|
| blca | 0.5816 | 0.6667 | 0.6325 | 0.4536 | 0.5285 |
| brca | 0.5284 | 0.4266 | 0.5458 | 0.5968 | 0.5920 |
| coadread | 0.4123 | 0.5761 | 0.5004 | 0.6479 | 0.4509 |
| hnsc | 0.5380 | 0.3854 | 0.5692 | 0.4274 | 0.4840 |
| kirc | 0.7358 | 0.6988 | 0.7456 | 0.6522 | 0.5353 |
| luad | 0.5109 | 0.4969 | 0.5425 | 0.4725 | pending |

## Observations

- The weakest fold is **not** consistently fold 4: fold 1 is the minimum twice,
  folds 0/3/4 once each. KIRC fold 4 is the only clear whole-fold collapse
  (best C in that fold is 0.556, i.e. the fold never ranked well).
- Validation set size does not explain the spread: per cancer the validation
  patient and event counts barely vary across folds (17–28 events), and
  `corr(C, n_val) = -0.055`, `corr(C, n_event) = -0.042`.
- With 17–28 events, the sampling s.e. of Harrell C is roughly ±0.06–0.08, so
  only the large gaps (KIRC f4, BLCA f3, HNSC f1) are outside noise.
- Fold-level rank order: KIRC ≫ BLCA > BRCA > COADREAD ≈ LUAD > HNSC.

## Status

29 of the 100 groups had completed (all UNI; no UNI2-h group started).
`uni/luad/fold_4` was running. Remaining: LUAD f4, then LUSC/SKCM/STAD/UCEC
UNI, then the 50 UNI2-h groups.

Machine-readable per-fold values: `uni_folds_completed.json`.
