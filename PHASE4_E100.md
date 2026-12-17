# BLCA Phase 4 and 5 · DSS · fold 1 and 3

Package BLCA_Fold13_Phase4_B16_E100_ValEvery1.pyz
SHA-256 f82b4b3464fad85b2fd95ab95bda28c511b5fd020a0a67b4611e83ec7e517063

The E50 results are exploratory only. Repeat E5 for 100 epochs and fit the original S readout (Baseline) from the same snapshots. Run E9–E14 in order. Each arm uses both folds, seed 13, batch 16, the v1 shared 4096 double views and its learning-rate rule. No survival outcomes enter SSL. Actual learning rates may differ across backbone objectives. Only train and validation splits are used.

| Arm | First stage | Fourth readout |
|---|---|---|
| Baseline | Same E5 encoder | Original S |
| E5 | MIIB + Geometry + 0.25 Offdiag + D−V | Product |
| E9 | MIIB + Geometry + D−V | Product |
| E10 | W/R/F alignment and entropy + D−V, no old synergy network | Product |
| E11 | MIIB + D−V | Product |
| E12 | Same as E5, sum instead of product | Sum |
| E13 | E5 backbone without D−V updates, fixed random interaction, D and V diagnostics only | Product |
| E14 | E5 with gradients allowed through shared input tokens | Product |

All arms omit HSIC penalties. Check E5/E12/E13 backbone hashes each epoch. Fit Four from scratch for each frozen epoch, using training-only inner CV. Store the epoch 100 fitted head and encoder. All 100 validation scores remain in each curve.csv. ValPeak1 and ValPeak5 are exploratory and cannot select the architecture.

After all 14 jobs, rank eight readouts by mean validation C-index at 100, then mean C over 91–100, then lower mean NLL at 100, then label. Report both folds and whether both exceed Baseline. The winner is a development candidate on reused folds. Confirm on independent data before generalization claims. No additional experiments are triggered.

Server session blca_phase4_e100
Log /data1/decur_runs/BLCA_phase4_20261217_01/train.log
Output /data1/decur_runs/BLCA_Fold13_Phase4_B16_E100_ValEvery1/summary/summary.json (phase5 key after all pairs complete)
Expected 800 paired epoch rows, 700 diagnostic rows, 700 paired differences. The queue validates the reports after completion. A nonzero exit.code needs investigation. The ten-cancer job stays paused.

Local checks: python -X utf8 -B build_phase4.py and python -X utf8 -I -B test_phase4.py E5. The latter uses synthetic bags only.
