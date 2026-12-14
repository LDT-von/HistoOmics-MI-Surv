# BLCA Four-only trajectory, folds 2-4 (2026-12-14)

Source: `explore/blca234-trajectory` at `5bd296bf58103fa1f40bbe75eddafcd64da5afe9`,
run on GPU 0 (RTX 5090) in a `git archive` export. BLCA / UNI / DSS / seed 13 /
folds 2, 3, 4. Validation splits only; outer test not touched. Four CLS head only.

Each fold replays the full paired MIIB pretraining from the V2 initialization,
saves checkpoints at epochs 20/40/60/80/100 (fold 2 continues to 120), and
selects a checkpoint by training-inner 4-fold CV (event-stratified) C-index,
tie-broken by NLL then earlier epoch. Readout weights and ridge multiplier are
then chosen on the selected checkpoint (20 configurations). The original
validation set is scored once per fold.

## Original-validation results

| fold | selected epoch | weights | ridge | C | NLL | vs V2 dC | vs round 1 dC | gap to 0.68 | seconds |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 100 | [1,1,1,1] | 0.25 | 0.5989 | 0.8647 | +0.0192 | -0.0104 | 0.0811 | 526.1 |
| 3 | 80 | [4,1,1,1] | 0.25 | 0.6273 | 0.7198 | +0.0098 | +0.0109 | 0.0527 | 469.6 |
| 4 | 60 | [1,1,4,1] | 0.25 | 0.5899 | 0.8175 | -0.0009 | -0.0285 | 0.0901 | 466.0 |
| macro | - | - | - | **0.6054** | **0.8007** | +0.0094 | -0.0094 | 0.0746 | 1465.9 |

The per-fold target of C near 0.68 was not reached. Inner-CV C (0.66-0.68) is
higher than original-validation C (0.59-0.63), so the inner selection is
optimistic relative to the held-out validation split. No fold's configuration
was chosen by its original-validation score. Block weights are not causal
effects.
