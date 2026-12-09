# UNI / UNI2-h Fusion vs four-CLS readouts, fold 0 (2026-12-09)

Split fold 0 across BLCA, KIRC, HNSC and SKCM, DSS endpoint, at most 4096 pathology
patches per patient. MIIB was self-supervised for 15 epochs once per job; the Fusion CLS
and four-CLS survival heads were then trained for 15 epochs each on the same frozen
encoder (seed 3). Both encoders use the same patients, slides and DSS labels.

- Code: `6696e68` (`source_commit` in `run_metadata.json`).
- UNI features: `/data/CPathPatchFeature/{cancer}/uni/pt_files`
- UNI2-h features: `/data1/decur_runs/UNI2H_FEATURES/{cancer}/pt_files`
  (the default `/data/CPathPatchFeature` has no UNI2-h folders)
- Device: `cuda:0`, torch `2.8.0+cu128`.
- Full run output (checkpoints, per-job `report.json`, logs): `/data1/decur_runs/HISTOOMICS_UNI_UNI2H_FOLD0_20261209_110459/`

## Results (`summary.csv`)

| Cancer | Features | Fusion C | Four C | Delta C (four-fusion) | Fusion NLL | Four NLL | Delta NLL |
|---|---|---|---|---|---|---|---|
| BLCA | UNI | 0.6109 | 0.6395 | +0.0285 | 0.9643 | 1.0275 | +0.0633 |
| BLCA | UNI2-h | 0.6014 | 0.5705 | -0.0309 | 1.0139 | 1.3515 | +0.3377 |
| KIRC | UNI | 0.6515 | 0.7552 | +0.1037 | 0.6382 | 0.6872 | +0.0490 |
| KIRC | UNI2-h | 0.7329 | 0.7653 | +0.0324 | 0.6661 | 0.8114 | +0.1453 |
| HNSC | UNI | 0.4559 | 0.3738 | -0.0821 | 0.8520 | 0.9962 | +0.1442 |
| HNSC | UNI2-h | 0.4906 | 0.5152 | +0.0247 | 0.8816 | 1.0070 | +0.1254 |
| SKCM | UNI | 0.4996 | 0.6048 | +0.1052 | 0.9425 | 1.0870 | +0.1445 |
| SKCM | UNI2-h | 0.5836 | 0.5844 | +0.0008 | 0.9245 | 1.2161 | +0.2917 |

## Per-epoch validation curves

The first run only evaluated validation C-index once, at the end. The same 8 jobs were
rerun (`HISTOOMICS_UNI_UNI2H_FOLD0_20261209_130322`) with `scripts/compare_blca_readouts.py`
extended to record validation C-index and NLL after every probe epoch; training is
unchanged and the final scores are bit-identical to the run above. The curves are in
`validation_curves.json` and `plots/c_index_per_epoch_fold0.png`.

| Cancer | Features | Fusion last / best(epoch) | Four last / best(epoch) |
|---|---|---|---|
| BLCA | UNI | 0.611 / 0.618 (11) | 0.639 / 0.672 (11) |
| BLCA | UNI2-h | 0.601 / 0.670 (8) | 0.571 / 0.666 (6) |
| KIRC | UNI | 0.652 / 0.661 (3) | 0.755 / 0.778 (12) |
| KIRC | UNI2-h | 0.733 / 0.745 (11) | 0.765 / 0.809 (11) |
| HNSC | UNI | 0.456 / 0.497 (8) | 0.374 / 0.585 (6) |
| HNSC | UNI2-h | 0.491 / 0.650 (1) | 0.515 / 0.713 (11) |
| SKCM | UNI | 0.500 / 0.525 (4) | 0.605 / 0.660 (12) |
| SKCM | UNI2-h | 0.584 / 0.616 (6) | 0.584 / 0.659 (2) |

The curves swing by 0.05-0.1 between adjacent epochs on a single-fold validation set, so
the per-epoch maxima are mostly noise peaks, not real performance. Only the last-epoch
checkpoint is saved; best-epoch selection would need a best checkpoint too.

## Notes

- Single fold, single seed. The C-index standard error is roughly 0.03-0.04, so none of
  these differences is a significance claim.
- On C-index the four-CLS readout is at least as good as Fusion in 6 of 8 jobs, but the
  sign flips by cancer and encoder (negative for HNSC/UNI and BLCA/UNI2-h).
- On NLL the four-CLS readout is worse in all 8 jobs (+0.049 to +0.338), which does not
  agree with its C-index advantage.
- LUAD fold 0 was not run: 9 of 520 UNI2-h slides are missing on this machine (the feature
  files were not found anywhere on disk). Re-run once they are available with
  `bash scripts/run_multicancer_readouts.sh --cancers luad --uni2-dir-template '/data1/decur_runs/UNI2H_FEATURES/{cancer}/pt_files'`.
