# 10-cancer five-fold queue — last-epoch and best-C means (2026-12-12 snapshot)

Source: `/data1/decur_runs/HISTOOMICS_10CANCER_5FOLD_20261210/summary.csv`
(rows with `status=complete`), snapshot taken 2026-12-12 15:44 UTC,
**67 of 100 groups complete, 0 failures**.

Protocol per group: 20 epochs MIIB self-supervised pretraining (4096 patches,
seed 3) → frozen encoder → 15 epochs four-CLS linear survival head, DSS
endpoint, RNA scaling `clamp`, patient batch 8.

- **last C** = epoch-15 validation Harrell C-index (fixed endpoint).
- **best C** = maximum validation C-index over probe epochs 1–15 (oracle
  epoch; validation-selected, reported for diagnosis only).
- Numbers in `fivefold_last_and_best.json` are per-fold values plus the
  five-fold means computed here.

## UNI — all 10 cancers complete (5/5 folds each)

| cancer | mean last C | sd | mean best C | sd | mean last NLL | last − best gap |
|---|---|---|---|---|---|---|
| blca | 0.5726 | 0.0846 | 0.6225 | 0.0567 | 1.0985 | −0.0499 |
| brca | 0.5379 | 0.0688 | 0.6317 | 0.0494 | 0.3676 | −0.0938 |
| coadread | 0.5175 | 0.0952 | 0.6122 | 0.0647 | 0.6052 | −0.0947 |
| hnsc | 0.4808 | 0.0759 | 0.5648 | 0.0419 | 1.0714 | −0.0840 |
| kirc | 0.6735 | 0.0855 | 0.6993 | 0.0882 | 0.7200 | −0.0258 |
| luad | 0.5147 | 0.0323 | 0.6421 | 0.0298 | 0.8640 | −0.1274 |
| lusc | 0.5117 | 0.0456 | 0.5459 | 0.0383 | 0.8745 | −0.0342 |
| skcm | 0.5482 | 0.0867 | 0.6264 | 0.0759 | 1.0605 | −0.0782 |
| stad | 0.5462 | 0.0533 | 0.5732 | 0.0305 | 0.9027 | −0.0270 |
| ucec | 0.6781 | 0.0880 | 0.7092 | 0.0937 | 0.4849 | −0.0311 |

Grand mean over the 10 cancers: **last C 0.5581**, **best C 0.6227**
(oracle gap **+0.0646**).

## UNI2-h — 3 cancers complete, HNSC 2/5 (running)

| cancer | folds | mean last C | sd | mean best C | sd | mean last NLL |
|---|---|---|---|---|---|---|
| blca | 5 | 0.5449 | 0.1096 | 0.6250 | 0.0582 | 1.2476 |
| brca | 5 | 0.6076 | 0.0630 | 0.6716 | 0.0674 | 0.5000 |
| coadread | 5 | 0.5610 | 0.0378 | 0.6928 | 0.0211 | 0.7205 |
| hnsc | 2 (partial) | 0.5604 | — | 0.6430 | — | 1.1437 |

Grand mean over the 3 complete cancers: **last C 0.5712**, **best C 0.6631**
(oracle gap **+0.0920**).

## Caveats (read before comparing UNI vs UNI2-h)

1. **The two encoders do not share splits or cohorts.** UNI inputs were built
   from `/data1/dataset_splits_summary/uni/<cancer>/fold_<k>.csv`, UNI2-h
   inputs from `…/uni2h/…` (different SHA256 in each `metadata.json`).
   Patient-overlap check on the manifests (fold 0):

   | cancer | UNI n | UNI2-h n | common | same split | different split |
   |---|---|---|---|---|---|
   | blca | 380 | 380 | 380 | 257 | 123 |
   | brca | 1043 | 775 | 773 | 527 | 246 |
   | coadread | 570 | 553 | 553 | 372 | 181 |
   | hnsc | 436 | 437 | 436 | 302 | 134 |

   BRCA UNI2-h drops 270 patients who have no UNI2-h patch features
   (`patients_dropped_for_missing_features` in its `metadata.json`), so e.g.
   BRCA UNI2-h 0.6076 (n=775) vs UNI 0.5379 (n=1043) mixes encoder, cohort
   and split effects and is **not** a paired encoder comparison.

2. **Best C is an oracle.** It selects the epoch on the same validation set
   used to report it, so it is an upper bound on what early stopping could
   recover, not a deployable estimate. The gap is largest where the probe
   over-trains (UNI luad +0.1274, coadread +0.0947, brca +0.0938) and smallest
   on kirc/ucec/stad/lusc (−0.026…−0.034).

3. **Fold-level spread is not a fold-index effect.** The worst fold is not
   systematically fold 4 (see `uni_5fold_queue_20261212/README.md`), and
   validation event counts are nearly constant across folds (17–28).

## Status

Remaining groups: UNI2-h hnsc folds 2–4, then kirc, luad, lusc, skcm, stad,
ucec (33 groups). At ~18 min/fold that is roughly 10 hours. This snapshot
should be regenerated once `summary.csv` reaches 100/100 and the HNSC
UNI2-h mean is a true five-fold mean.
