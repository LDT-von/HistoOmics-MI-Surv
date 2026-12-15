# MIIB loss and CLS diagnostics on existing BLCA 2-4 runs (2026-12-15)

Read-only aggregation of already-written training histories. No training,
inference, gradient computation or GPU work. Aggregated by `aggregate.py`
from `history.jsonl` and `report.json` in:

- r100: `/data1/HistoOmics-offdiag234.3LUIVM1X/offdiag234`
- r500: `/data1/HistoOmics-offdiag500.DYIgsUl7/offdiag234`
- rotate: `/data1/HistoOmics-rotate234.ir9HRyIJ/rotate234`

## Loss decomposition (verified against source and logs)

`comparison_miib.py` (`entropy_weight = 0.01`):

L_MIIB = diversity - alignment - synergy_alignment - 0.01*(entropy + synergy_entropy)

`offdiag234.py`: L_geometry = original_geometry + 0.25*offdiag, L_total = L_MIIB + L_geometry.

Reconstruction from logged terms: `miib + geometry` equals logged `loss` exactly
(max_abs 0.0). Rebuilding `miib`/`geometry` from their terms has max_abs error
2.4e-8 to 3.6e-8 (float rounding, not zero).

## Loss trajectories (r100 fold 2; epochs 1/5/10/20/50/100)

| term | 1 | 5 | 10 | 20 | 50 | 100 |
|---|---|---|---|---|---|---|
| alignment | 0.7372 | 0.7365 | 0.7108 | 0.7131 | 0.7208 | 0.7278 |
| synergy_alignment | 0.2552 | 0.6390 | 0.7812 | 0.8134 | 0.8417 | 0.8510 |
| entropy | 4.895 | 5.547 | 6.559 | 6.958 | 6.273 | 5.646 |
| synergy_entropy | 4.923 | 4.576 | 4.565 | 4.656 | 4.804 | 4.813 |
| diversity | 0.2384 | 0.1656 | 0.0636 | 0.0446 | 0.0131 | 0.0040 |
| original_geometry | 0.0837 | 0.0938 | 0.0699 | 0.0417 | 0.0216 | 0.0129 |
| offdiag | 0.2789 | 0.2301 | 0.1765 | 0.1294 | 0.0579 | 0.0425 |
| mean_grad_norm | 3.019 | 2.590 | 1.438 | 0.980 | 0.508 | 0.319 |

Alignment plateaus by epoch ~10; synergy_alignment keeps rising and saturates
after ~50; diversity is nearly gone by epoch 20. Total-loss decrease comes
mostly from diversity and rising synergy_alignment, with geometry falling
0.172 -> 0.024. Loss values say nothing about gradient conflicts.

## CLS variance at the selected epoch (synergy / mean of other three)

| run/fold | fusion | wsi | rna | synergy | ratio |
|---|---|---|---|---|---|
| r100 f2 | 0.249 | 0.243 | 0.304 | 0.132 | 0.50 |
| r100 f3 | 0.268 | 0.238 | 0.338 | 0.097 | 0.35 |
| r100 f4 | 0.253 | 0.210 | 0.322 | 0.096 | 0.37 |
| rotate f2 | 0.226 | 0.257 | 0.251 | 0.091 | 0.37 |
| rotate f3 | 0.220 | 0.227 | 0.251 | 0.068 | 0.29 |
| rotate f4 | 0.225 | 0.204 | 0.261 | 0.076 | 0.33 |

No branch is near zero (minimum 0.068); synergy is the most concentrated but
low variance alone is not evidence of collapse.

## Fold 2 CV vs validation

All four (factor, alpha) mean inner-CV scores rise under rotation
(+0.013 to +0.023), while original-validation C falls 0.6317 -> 0.6173
(paired 95% CI [-0.0702, +0.0422], crossing zero). Rotation also has a larger
entropy scale (~8.1-8.3 vs 4.8-6.0), a smaller initial mean_grad_norm
(1.89 vs 3.02) and larger inner-fold spread. These are correlations only; the
76-patient validation set has roughly +/-0.05-0.08 sampling error.

## Corrections to earlier reporting

- The r100 encoder checkpoints are NOT missing: `encoder_best.pt` and
  `encoder_last.pt` exist in all three folds (134,525,409 bytes each), as do
  `four.npz`, `report.json` and `history.jsonl`. An earlier `rg -c` count of
  "2 of 4" was wrong and is superseded by this stat-based check.
- An earlier Table C row for epoch 1 and 50 of fold 2 mixed in rotate234
  values. The r100 fold 2 correct values are epoch 1: miib -0.852174,
  geometry 0.153378, loss -0.698796; epoch 50: miib -1.660228,
  geometry 0.036052, loss -1.624176.

## Not available

`gradients.json`, `explanation.json`, `brief.json` and `comparison.json` do not
exist for any of these runs, so gradient norms, gradient conflicts, cosine
distributions, hinge activation rates, CKA and Synergy redundancy metrics could
not be read.
