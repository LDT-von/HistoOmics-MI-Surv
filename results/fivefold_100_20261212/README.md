# 10-cancer five-fold queue — final results (all 100 groups)

Source: `/data1/decur_runs/HISTOOMICS_10CANCER_5FOLD_20261210/summary.csv`,
**100/100 groups complete, 0 failures** (queue finished 2026-12-12 23:34:39 UTC).
Each group: 20 epochs MIIB self-supervised pretraining (4096 patches, seed 3)
→ frozen encoder → 15 epochs four-CLS linear survival head, DSS endpoint,
RNA scaling `clamp`, patient batch 8.

- **last C** = epoch-15 validation Harrell C-index (fixed endpoint).
- **best C** = max validation C-index over probe epochs 1–15 (oracle epoch,
  validation-selected; an upper bound, not deployable).
- **NLL** = epoch-15 discrete NLL.
- SDs are across the five folds. Per-fold values: `fivefold_last_and_best.json`.

## UNI (10 cancers × 5 folds)

| cancer | last C | sd | best C | sd | NLL |
|---|---|---|---|---|---|
| ucec | 0.6782 | 0.0880 | 0.7092 | 0.0937 | 0.4849 |
| kirc | 0.6735 | 0.0855 | 0.6993 | 0.0883 | 0.7200 |
| blca | 0.5726 | 0.0846 | 0.6225 | 0.0567 | 1.0985 |
| skcm | 0.5482 | 0.0867 | 0.6264 | 0.0760 | 1.0605 |
| stad | 0.5462 | 0.0533 | 0.5732 | 0.0305 | 0.9027 |
| brca | 0.5379 | 0.0688 | 0.6317 | 0.0494 | 0.3676 |
| coadread | 0.5175 | 0.0952 | 0.6121 | 0.0647 | 0.6052 |
| luad | 0.5147 | 0.0323 | 0.6421 | 0.0298 | 0.8640 |
| lusc | 0.5117 | 0.0456 | 0.5459 | 0.0383 | 0.8746 |
| hnsc | 0.4808 | 0.0759 | 0.5648 | 0.0419 | 1.0714 |
| **grand mean** | **0.5581** | — | **0.6227** | — | — |

## UNI2-h (10 cancers × 5 folds)

| cancer | last C | sd | best C | sd | NLL |
|---|---|---|---|---|---|
| ucec | 0.7324 | 0.1003 | 0.7783 | 0.0724 | 0.5586 |
| kirc | 0.6850 | 0.0711 | 0.7411 | 0.0318 | 0.9101 |
| brca | 0.6076 | 0.0630 | 0.6716 | 0.0674 | 0.5000 |
| skcm | 0.6013 | 0.0599 | 0.6622 | 0.0614 | 1.1899 |
| luad | 0.5795 | 0.0640 | 0.6109 | 0.0366 | 1.0138 |
| coadread | 0.5610 | 0.0379 | 0.6928 | 0.0211 | 0.7205 |
| stad | 0.5483 | 0.0818 | 0.6342 | 0.0659 | 1.0262 |
| blca | 0.5449 | 0.1096 | 0.6250 | 0.0582 | 1.2476 |
| hnsc | 0.5168 | 0.0827 | 0.6446 | 0.0343 | 1.1324 |
| lusc | 0.5110 | 0.0459 | 0.5919 | 0.0371 | 1.0112 |
| **grand mean** | **0.5888** | — | **0.6653** | — | — |

## Per-cancer side by side (last C)

| cancer | UNI | UNI2-h | Δ |
|---|---|---|---|
| ucec | 0.6782 | 0.7324 | +0.054 |
| kirc | 0.6735 | 0.6850 | +0.012 |
| brca | 0.5379 | 0.6076 | +0.070 |
| skcm | 0.5482 | 0.6013 | +0.053 |
| luad | 0.5147 | 0.5795 | +0.065 |
| coadread | 0.5175 | 0.5610 | +0.044 |
| stad | 0.5462 | 0.5483 | +0.002 |
| blca | 0.5726 | 0.5449 | −0.028 |
| hnsc | 0.4808 | 0.5168 | +0.036 |
| lusc | 0.5117 | 0.5110 | −0.001 |

## Caveats

1. **UNI and UNI2-h do not share splits or cohorts.** UNI inputs came from
   `/data1/dataset_splits_summary/uni/…`, UNI2-h from `…/uni2h/…` (different
   SHA256 in `metadata.json`). BRCA UNI2-h has 775 patients vs UNI's 1043
   (270 lack UNI2-h patch features). The Δ column therefore mixes encoder,
   cohort and split effects and is **not** a paired comparison.
2. **best C is an oracle**: the epoch is chosen on the same validation set.
3. 22 of 100 folds are below C = 0.50. Worst: UNI2-h BLCA fold 2 (0.353),
   UNI HNSC fold 1 (0.385), UNI COADREAD fold 0 (0.412).
4. Only validation splits were evaluated; no outer test was touched.
