# BLCA E100 · 2026-12-17 · Validation results

Training commit 399fc10664afeeaae92fcbab3dbc22d7e8ce461c. Server aggregate complete=true, 1600 validation points. Queue exit code 1 remains under investigation. Do not treat this as a clean end-to-end acceptance. CSV and plots were regenerated locally from the server summary.json (SHA256 9962b2cd9f38e6d88ff9cc902bda4e94e28031cc2bbb07b2cee6357201821e62) using scripts/phase4_reports.py for figures. The epoch 100 ranking was reproduced locally.

| Readout | Fold 1 C | Fold 3 C | Mean C |
|---|---:|---:|---:|
| Baseline | 0.742809 | 0.668852 | 0.705831 |
| E5 product | 0.757191 | 0.665574 | 0.711382 |
| E9 without Offdiag | 0.758037 | 0.671038 | 0.714538 |
| E10 replacement | 0.730964 | 0.676503 | 0.703734 |
| E11 MIIB + D−V | 0.702200 | 0.631694 | 0.666947 |
| E12 sum | 0.745347 | 0.684153 | 0.714750 |
| E13 frozen random | 0.736887 | 0.687432 | 0.712159 |
| E14 shared gradients | 0.699662 | 0.636066 | 0.667864 |

All scores are fixed epoch 100 validation C-indices. Means use unrounded inputs. See [protocol](../../PHASE4_E100.md). E12 and E9 differ by only 0.000212 in mean and trade places across folds. E13 versus E5 also changes sign by fold. These comparisons alone cannot establish that D−V improves over random features, or that a representation is pure synergy.
