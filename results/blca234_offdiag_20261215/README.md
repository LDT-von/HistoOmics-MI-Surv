# BLCA Four-only with patient off-diagonal similarity, folds 2-4 (2026-12-15)

Source: `explore/blca234-offdiag` at `beb9a4291aa9e03107320f90ac31e3e03b72b15b`
(tree `4fda02f5`). BLCA / UNI / DSS / seed 13 / folds 2, 3, 4. Four CLS head only,
no single-fusion arm, no outer test. Each fold retrains the full paired MIIB from
scratch with the original geometry loss plus a patient off-diagonal similarity
loss (weight 0.25): per eight-patient batch, self-similarity removed, U-centered,
cosine-matched across patients for the pre-projection Fusion, WSI and RNA views.
The Four head is fit with the third-round `rank234` inner-CV selection rule
(`factor` in {0.25, 1}, `alpha` in {0.5, 2}); the original validation set is
scored once per fold.

- `r100`: as specified, at most 100 epochs (`/data1/HistoOmics-offdiag234.3LUIVM1X`).
- `r500`: same experiment with `MAX_EPOCH` raised to 500
  (`/data1/HistoOmics-offdiag500.DYIgsUl7`). All folds reached the stability
  criterion at epochs 105-112, so the larger budget did not lengthen training.

## Original-validation results

| run | fold | epochs | selected | weights / ridge / alpha | C | NLL | gap to 0.68 |
|---|---|---|---|---|---|---|---|
| r100 | 2 | 100 | 100 | f1 / a2 | 0.6317 | 0.8529 | 0.0483 |
| r100 | 3 | 100 | 100 | f0.25 / a2 | 0.6710 | 0.7068 | 0.0090 |
| r100 | 4 | 100 | 100 | f0.25 / a0.5 | 0.6664 | 0.7960 | 0.0136 |
| r100 | macro | - | - | - | **0.6564** | **0.7853** | 0.0236 |
| r500 | 2 | 111 | 111 | f1 / a2 | 0.6309 | 0.8529 | 0.0491 |
| r500 | 3 | 105 | 105 | f0.25 / a2 | 0.6721 | 0.7068 | 0.0079 |
| r500 | 4 | 112 | 112 | f0.25 / a0.5 | 0.6664 | 0.7959 | 0.0136 |
| r500 | macro | - | - | - | **0.6565** | **0.7852** | 0.0235 |

All paired 95% intervals versus round 3 cross zero, so the improvement over
round 3 is not established. The 100- and 500-epoch budgets differ by less than
0.001 in macro C.
