# BLCA secondary-view rotation, folds 2-4 (2026-12-15)

Source: `explore/blca234-rotate` at `25885ea573ad32bd61208d24b15441be114a0ef5`
(tree `6c006562`). BLCA / UNI / DSS / seed 13 / folds 2, 3, 4. Full paired MIIB
plus one Four head. The only change from the fixed-view design is the index of
the second pathology view used in training: group 0 stays primary, and the
second group rotates through the remaining interleaved 256-row groups. Patient
order, noise streams and initialization are unchanged. Checkpoint choice uses
training monitoring only; the Four head uses the inner-CV factor/alpha grid;
the original validation set is scored once. No outer test.

`NOON_BASE_DIR` was the round-5 r100 directory
(`/data1/HistoOmics-offdiag234.3LUIVM1X/offdiag234`). No completed fixed-view
(round-6) archive existed on this machine, so `NOON_FIXED_DIR` was unset and the
only comparison is r100 (batch 8).

## Original-validation results

| fold | epochs / steps | selected | factor / alpha | C | NLL | vs r100 dC | 95% CI | gap to 0.68 | seconds |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 100 / 1900 | 100 | 0.25 / 0.5 | 0.6173 | 0.8561 | -0.0144 | [-0.0702, 0.0422] | 0.0627 | 306 |
| 3 | 95 / 1805 | 95 | 0.25 / 2 | 0.6601 | 0.7230 | -0.0109 | [-0.0654, 0.0444] | 0.0199 | 295 |
| 4 | 100 / 1900 | 100 | 0.25 / 0.5 | 0.6913 | 0.7848 | +0.0249 | [-0.0344, 0.0847] | -0.0113 | 304 |
| macro | - | - | - | **0.6562** | **0.7880** | -0.0001 | - | 0.0238 | 910 |

Fold 4 exceeds 0.68; folds 2 and 3 do not. All paired intervals versus r100
cross zero, so the rotation shows no measurable ranking gain. Intervals
resample validation patients from fixed predictions only.

## Coverage (304 training patients per fold, 303 rotating)

| fold | available rows | fixed rows | rows at selected epoch | extra rows |
|---|---|---|---|---|
| 2 | 5,822,204 | 155,392 | 1,210,112 | 1,054,720 |
| 3 | 5,854,805 | 155,392 | 1,220,096 | 1,064,704 |
| 4 | 5,977,362 | 155,392 | 1,216,768 | 1,061,376 |

Each patient covers at most 4096 distinct feature rows; this is not a count of
independent tissue regions.

## Performance

- Train patients/s: 331.3 / 300.0 / 304.5; median epoch 1.80-1.85 s.
- GPU utilization during updates: mean 35.7-37.6%, peak 40-43%.
- Peak allocated memory: 5970 / 6011 / 5999 MiB.
- Benchmark on fixed input: cached16 is 2.34x and cached8 1.22x original8.
