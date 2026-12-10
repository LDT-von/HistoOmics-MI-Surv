# Epoch sweep: Fusion vs four-CLS readout, KIRC/SKCM fold 0 (2026-12-09)

Paired sweep on KIRC and SKCM fold 0 (DSS, 4096 patches per patient, seed 3), UNI and
UNI2-h, with MIIB SSL epochs = probe epochs in {30, 40, 50}. Each job pretrains MIIB once,
then trains the Fusion CLS and four-CLS heads on the same frozen encoder. Per-epoch
validation C-index and NLL are recorded (`sweep_scores.json`).

- Code: `ed690d5` (`source_commit`).
- Raw output: `/data1/decur_runs/HISTOOMICS_EPOCH_SWEEP_FOLD0_20261209_144819/` (12 jobs, `best_c_vs_epochs.png`).
- UNI2-h features: `/data1/decur_runs/UNI2H_FEATURES/{cancer}/pt_files`.

## Best-epoch and last-epoch validation C-index

| Cancer | Features | Epochs | Fusion last / best (ep) | Four last / best (ep) | best dC | last dC |
|---|---|---|---|---|---|---|
| KIRC | UNI | 30 | 0.628 / 0.641 (3) | 0.666 / 0.675 (15) | +0.033 | +0.038 |
| KIRC | UNI | 40 | 0.646 / 0.646 (5) | 0.636 / 0.731 (20) | +0.085 | -0.010 |
| KIRC | UNI | 50 | 0.647 / 0.675 (3) | 0.654 / 0.680 (30) | +0.004 | +0.007 |
| KIRC | UNI2-h | 30 | 0.755 / 0.785 (18) | 0.724 / 0.814 (15) | +0.029 | -0.031 |
| KIRC | UNI2-h | 40 | 0.780 / 0.788 (20) | 0.647 / 0.760 (29) | -0.028 | -0.133 |
| KIRC | UNI2-h | 50 | 0.778 / 0.796 (18) | 0.724 / 0.797 (26) | +0.001 | -0.053 |
| SKCM | UNI | 30 | 0.534 / 0.534 (1) | 0.591 / 0.613 (16) | +0.079 | +0.057 |
| SKCM | UNI | 40 | 0.500 / 0.500 (1) | 0.566 / 0.590 (12) | +0.090 | +0.066 |
| SKCM | UNI | 50 | 0.500 / 0.500 (1) | 0.528 / 0.579 (24) | +0.079 | +0.028 |
| SKCM | UNI2-h | 30 | 0.556 / 0.620 (2) | 0.612 / 0.664 (4) | +0.044 | +0.055 |
| SKCM | UNI2-h | 40 | 0.648 / 0.662 (35) | 0.562 / 0.653 (2) | -0.010 | -0.086 |
| SKCM | UNI2-h | 50 | 0.590 / 0.659 (48) | 0.620 / 0.672 (14) | +0.013 | +0.030 |

## Notes

- Single fold, single seed. C-index SE is roughly 0.03-0.04, so these differences are not
  significance claims. No multi-seed runs were made.
- "Four-CLS is clearly better" is not supported: best dC is consistently positive only for
  SKCM/UNI; KIRC and UNI2-h jobs flip sign. On NLL the four-CLS readout is worse in every job.
- UNI2-h has clearly higher absolute C than UNI for the same cancer and epoch budget
  (KIRC Fusion best 0.785-0.796 vs 0.641-0.675; SKCM 0.620-0.662 vs 0.500-0.534).
- More SSL epochs do not monotonically help: best C often appears at early-to-mid epochs
  regardless of the 30/40/50 budget.
