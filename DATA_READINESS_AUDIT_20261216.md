# 2026-12-16 Read-Only Multi-Cancer Data Audit

## Scope

This record documents a read-only audit only. No training was started. No source code,
data, splits, labels, manifests, reports, or experiment results on the server were
modified. No patient data, features, or weights were uploaded.

Code was fetched into an independent directory so that the existing server workspace
and its uncommitted/untracked files remained untouched:

- branch: `explore/blca5-shared4096-b16`
- target commit: `1367203db5fb3a667125a82adb2cbcc86bfdb3af`
- protection tag `histoomics-mi-surv-v1.0.0`: `9be5d752c90fb988db7e62fef047cae8617cb81f`

The audit read `BASELINE_V1.md` and `scripts/shared4096.py`. BLCA v1 uses DSS, UNI
width 1024, the original folds 0-4, at most 4096 uniformly sampled patches per patient
per epoch, an RNA scaler fitted only on training-fold RNA, and four survival bins whose
edges are fitted only from uncensored training-fold times. Validation predictions are
used for snapshot ranking only. External test data was not read.

## Prepared cohorts

Prepared inputs were found under `/data1/decur_runs/MULTICANCER_5FOLD_INPUTS` for ten
cancers: BLCA, BRCA, COADREAD, HNSC, KIRC, LUAD, LUSC, SKCM, STAD, and UCEC. Every
fold has `manifest.csv`, `survival_reference.csv`, `genes.txt`, `metadata.json`, and
one finite one-dimensional RNA `.npy` per paired patient. DSS labels were present in
all clinical tables. All WSI and RNA references resolved; no duplicate patient occurred
within a fold; train/validation sets were disjoint; validation folds were mutually
exclusive and covered the full paired cohort. Training-only RNA scaling and training-
only bin edges matched the target implementation for all ten cancers.

Patient-level patch totals were computed from the fold0 manifest for every paired
patient by summing all WSI feature rows. Counts below 4096 are tolerated by the target
implementation because short bags are kept in full, but several cohorts have a visibly
different patch-budget distribution from BLCA.

| Cancer | Paired patients | UNI dim | RNA dim | Patient patch median | DSS events | Five folds | Directly usable by `shared4096.py` | Missing / caveat |
|---|---:|---:|---:|---:|---:|---|---|---|
| BLCA | 380 | 1024 | 17025 | 16937.5 | 128 | yes | yes, target protocol | none |
| BRCA | 1043 | 1024 | 17051 | 10569 | 98 | yes | data ready; entry point must be generalized | script hardcodes BLCA and 303-305 train patients |
| COADREAD | 570 | 1024 | 14866 | 2048 | 90 | yes | data ready; entry point must be generalized | mostly 2048-patch capped features |
| HNSC | 436 | 1024 | 17518 | 2048 | 140 | yes | data ready; entry point must be generalized | mostly 2048-patch capped features |
| KIRC | 488 | 1024 | 17054 | 2048 | 114 | yes | data ready; entry point must be generalized | mostly 2048-patch capped features |
| LUAD | 457 | 1024 | 16952 | 10468 | 132 | yes | data ready; entry point must be generalized | script must be generalized |
| LUSC | 454 | 1024 | 17025 | 9913 | 125 | yes | data ready; entry point must be generalized | script must be generalized |
| SKCM | 388 | 1024 | 17021 | 2048 | 165 | yes | data ready; entry point must be generalized | mostly 2048-patch capped features |
| STAD | 362 | 1024 | 14184 | 2048 | 104 | yes | data ready; entry point must be generalized | mostly 2048-patch capped features |
| UCEC | 487 | 1024 | 14861 | 2048 | 52 | yes | data ready; entry point must be generalized | mostly 2048-patch capped features |

DSS event counts are deduplicated over the full paired cohort, not summed over five
folds. Patient patch totals are from fold0, whose manifest covers the full cohort.

## Fold counts

Format: patients/events, folds 0 through 4.

| Cancer | Train | Validation |
|---|---|---|
| BLCA | 303/101, 305/102, 304/101, 304/105, 304/103 | 77/27, 75/26, 76/27, 76/23, 76/25 |
| BRCA | 834/79, 834/79, 834/78, 835/78, 835/78 | 209/19, 209/19, 209/20, 208/20, 208/20 |
| COADREAD | 455/72, 456/72, 455/71, 456/72, 458/73 | 115/18, 114/18, 115/19, 114/18, 112/17 |
| HNSC | 348/112, 348/112, 348/112, 350/112, 350/112 | 88/28, 88/28, 88/28, 86/28, 86/28 |
| KIRC | 390/91, 390/91, 390/91, 391/92, 391/91 | 98/23, 98/23, 98/23, 97/22, 97/23 |
| LUAD | 366/105, 365/105, 365/106, 366/107, 366/105 | 91/27, 92/27, 92/26, 91/25, 91/27 |
| LUSC | 365/101, 363/99, 362/100, 363/100, 363/100 | 89/24, 91/26, 92/25, 91/25, 91/25 |
| SKCM | 310/131, 310/131, 310/132, 311/133, 311/133 | 78/34, 78/34, 78/33, 77/32, 77/32 |
| STAD | 288/83, 289/83, 291/84, 290/83, 290/83 | 74/21, 73/21, 71/20, 72/21, 72/21 |
| UCEC | 389/42, 389/41, 390/42, 390/41, 390/42 | 98/10, 98/11, 97/10, 97/11, 97/10 |

## Patch distribution

Patient totals, then patients below 4096:

| Cancer | Min / median / max patient patches | Patients below 4096 |
|---|---:|---:|
| BLCA | 445 / 16937.5 / 204582 | 18/380, 4.74% |
| BRCA | 142 / 10569 / 68708 | 182/1043, 17.45% |
| COADREAD | 2048 / 2048 / 6144 | 563/570, 98.77% |
| HNSC | 2048 / 2048 / 8192 | 418/436, 95.87% |
| KIRC | 2048 / 2048 / 6144 | 483/488, 98.98% |
| LUAD | 127 / 10468 / 191821 | 116/457, 25.38% |
| LUSC | 162 / 9913 / 225074 | 106/454, 23.35% |
| SKCM | 2048 / 2048 / 18432 | 371/388, 95.62% |
| STAD | 2048 / 2048 / 4096 | 337/362, 93.09% |
| UCEC | 2048 / 2048 / 16384 | 447/487, 91.79% |

All inspected UNI tensors were finite `float32` arrays with width 1024.

## Other partially available cancers

- `cptac_nsclc`: 2146 UNI `.pt` files; no matching clinical/RNA inter matrix and no five-fold directory.
- `nsclc`: 1052 UNI `.pt` files; no matching clinical/RNA inter matrix and no five-fold directory.
- `cptac_luad`: clinical and RNA present; no UNI feature directory and no five-fold directory.
- `cptac_lusc`: clinical and RNA present; no UNI feature directory and no five-fold directory.
- `gbmlgg`: clinical and RNA present; no UNI feature directory and no five-fold directory. The clinical table exposed DSS columns only in this audit.

## Paths

For each prepared cancer `<cancer>` in the ten-cohort table:

- clinical: `/data1/dataset_csv/clinical/all/<cancer>.csv`
- RNA matrix: `/data1/dataset_csv/raw_rna_data_inter/<cancer>_rna_inter.csv`
- original five folds: `/data1/dataset_csv/splits/5fold/<cancer>/fold_0.csv` through `fold_4.csv`
- UNI patches: `/data/CPathPatchFeature/<cancer>/uni/pt_files`
- prepared inputs: `/data1/decur_runs/MULTICANCER_5FOLD_INPUTS/<cancer>_fold0` through `<cancer>_fold4`
- existing experiment reports: `/data1/decur_runs/HISTOOMICS_10CANCER_5FOLD_20261210/uni/<cancer>/fold_0/report.json` through `fold_4/report.json`, with a parallel `uni2-h` tree

Preparation/audit scripts in the target checkout:

- `scripts/build_multicancer_fivefold_inputs.sh`
- `scripts/build_parity_manifest.py`
- `scripts/check_multicancer_fivefold_inputs.py`
- `scripts/make_development_folds.py`
- `scripts/shared4096.py`

## Conclusion

BLCA is the only cancer directly runnable by the current hardcoded BLCA entry point.
The other nine prepared cohorts have complete BLCA-compatible data inputs but require
the experiment entry point to be generalized for cancer name, cohort size, and batch
schedule. BLCA, BRCA, LUAD, and LUSC have similarly unbounded natural patch
distributions; COADREAD, HNSC, KIRC, SKCM, STAD, and UCEC are predominantly capped at
2048 patches and should be treated as a protocol difference rather than missing data.
The five partially available cancers listed above need additional preprocessing or
data preparation.

Status: read-only audit complete. Awaiting the next instruction.
