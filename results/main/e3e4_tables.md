# E3 / E4 (Qwen2.5-7B-Instruct-AWQ, Kaggle run madmm-e2-debate)

## E3. Response surface

Accuracy of one second-round agent shown c correct and e wrong first-round answers (2 samples per cell). (0,0) = pool accuracy (no memories).

### contested set (200 questions; mean pool accuracy 51.1%)

| c \ e | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| 0 | 51.1 (pool) | 39.0 | 38.0 | 37.0 |
| 1 | 98.0 | 80.2 | 70.2 | – |
| 2 | 97.5 | 85.8 | – | – |
| 3 | 98.0 | – | – | – |

### wide set (400 questions; mean pool accuracy 58.1%)

| c \ e | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| 0 | 58.1 (pool) | 43.4 | – | – |
| 1 | 96.2 | 79.1 | – | – |
| 2 | – | – | – | – |
| 3 | – | – | – | – |

Contested cells with ≥2 wrong memories: accuracy 42.5% when the wrong answers agree (n=266) vs 50.1% when they differ (n=934).

### Model comparison (5-fold CV grouped by question, all E3 samples)

| Model | parameters (full-data fit) | held-out log loss | held-out Brier |
|---|---|---|---|
| plan | b_c=2.46, b_e=0.28, b_ce=-0.76 | 0.4397 | 0.1420 |
| plan+b0 | b_c=2.66, b_e=0.17, b_ce=-0.86, b0=-0.22 | 0.4394 | 0.1414 |
| plan+bp | b_c=2.35, b_e=0.21, b_ce=-0.73, b0=-0.06, b_p=0.60 | 0.4310 | 0.1386 |
| A2.1 | alpha=0.385 | 0.5740 | 0.1674 |
| A2.1*p | alpha=0.003 | 0.6762 | 0.2395 |

plan+b0 coefficients with 95% cluster-bootstrap CIs (200 resamples by question): b_c=2.66 [2.19, 3.08], b_e=0.17 [0.01, 0.32], b_ce=-0.86 [-1.10, -0.63], b0=-0.22 [-0.53, 0.08]

At e=0 (only correct memories shown) Assumption 2.1 predicts accuracy 1.0; measured 97.2% (n=2000).

## E4. Oracle masking (mixed first rounds only: 1 or 2 of 3 agents right)

n = 976 questions. Oracle mask keeps exactly the correct first-round answers. Accuracy % (majority of 3).

| Method | 1/3 right | 2/3 right | all mixed | 95% CI |
|---|---|---|---|---|
| Vote-R1(3) | 19.4 | 99.6 | 65.4 | [62.4, 68.3] |
| SC-8 | 55.4 | 95.3 | 78.3 | [75.7, 80.8] |
| MAD | 61.6 | 92.1 | 79.1 | [76.5, 81.7] |
| MAD-M2(O) | 58.5 | 87.1 | 74.9 | [72.1, 77.7] |
| MAD-M2(S) | 59.2 | 93.0 | 78.6 | [76.0, 81.0] |
| Oracle mask | 96.4 | 99.3 | 98.1 | [97.1, 98.9] |

Oracle − MAD on mixed questions: +19.0 pp [+16.5, +21.4] (McNemar p=4.1e-56). Agent-level accuracy: oracle 97.2%, MAD 78.6%.
Ceiling on the full core set (2,867 q): MAD + 6.45 pp if every mixed question got the oracle mask and nothing else changed.

