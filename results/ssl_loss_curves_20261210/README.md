# MIIB stage-1 self-supervised training loss (2026-12-10)

Extracted only from existing server outputs: `ssl.history` in each `report.json`
(stage `miib_ssl`), after checking `ssl.epochs` and the epoch numbering. Stage-2 survival
NLL and C-index are not included.

- 15 epochs: `/data1/decur_runs/HISTOOMICS_UNI_UNI2H_FOLD0_20261209_130322/`
- 30/40/50 epochs: `/data1/decur_runs/HISTOOMICS_EPOCH_SWEEP_FOLD0_20261209_144819/`
- KIRC and SKCM, DSS fold 0, UNI and UNI2-h. All 16 runs present, none missing.

## Final-epoch self-supervised loss

| Cancer | Features | 15 | 30 | 40 | 50 |
|---|---|---|---|---|---|
| KIRC | UNI | -1.310529 | -1.331139 | -1.468798 | -1.598629 |
| KIRC | UNI2-h | -1.619747 | -1.638427 | -1.643492 | -1.646015 |
| SKCM | UNI | -0.999255 | -1.137523 | -1.159030 | -1.171546 |
| SKCM | UNI2-h | -1.614201 | -1.649916 | -1.650468 | -1.651520 |

This is the MIIB objective value, not a survival metric; its scale is not comparable to NLL.
Full per-epoch curves, minimum loss and epoch, and source paths are in `ssl_loss_curves.json`.
