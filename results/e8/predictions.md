# E8 predictions, written before any held-out debate was run

Accuracy %, 200 held-out questions per cell, lenient grading for multiple choice. A = surface fitted on the original E3 grid design; B = surface fitted on the full grid (model form chosen by cross-validation on the fit rows). 90% interval for B from a cluster bootstrap over fit questions.

| Cell | blind | fit q / rows (A rows) | B form | SC-8 | Vote-R1(3) | pred. MAD, A | pred. MAD, B [90%] | pooled Qwen surface | pred. M2(O) − MAD (B) | router (B vs SC-8) |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen7/math | no | 125 / 1560 (894) | difficulty interactions | 65.0 | 58.5 | 62.8 | 60.1 [58.2, 62.1] | 63.7 | -0.4 | vote |
| qwen7/mmlu_pro | no | 129 / 1600 (888) | difficulty interactions | 41.0 | 39.5 | 41.8 | 44.1 [42.4, 45.9] | 47.5 | -4.1 | debate |
| qwen7/csqa | yes | 92 / 1276 (780) | plain | 80.0 | 79.0 | 81.6 | 82.7 [80.8, 84.9] | 83.7 | -2.7 | debate |
| llama8/math | yes | 149 / 1616 (856) | difficulty interactions | 39.0 | 24.0 | 32.0 | 29.3 [27.4, 31.8] | 32.8 | +0.1 | vote |
| llama8/mmlu_pro | yes | 143 / 1748 (968) | plain | 35.0 | 28.0 | 26.9 | 28.3 [26.7, 30.5] | 37.4 | -0.2 | vote |
| llama8/csqa | yes | 88 / 1240 (786) | plain | 77.0 | 75.5 | 76.3 | 75.8 [74.5, 77.4] | 80.3 | -1.9 | vote |
| phi4/math | yes | 147 / 1892 (1104) | plain | 46.5 | 31.5 | 34.3 | 38.7 [36.2, 41.2] | 41.6 | -0.8 | vote |
| phi4/mmlu_pro | yes | 141 / 1738 (972) | difficulty interactions | 38.0 | 36.0 | 41.8 | 40.8 [38.4, 43.8] | 45.6 | -1.9 | debate |
| phi4/csqa | yes | 120 / 1796 (1170) | plain | 71.5 | 66.0 | 66.7 | 68.1 [65.7, 70.2] | 74.3 | +0.8 | vote |
| qwen32/math | yes | 79 / 986 (582) | difficulty interactions | 80.5 | 76.0 | 75.6 | 76.1 [75.0, 77.5] | 79.7 | -1.3 | vote |
| qwen32/mmlu_pro | yes | 89 / 1128 (672) | plain | 58.0 | 56.0 | 58.6 | 58.9 [56.8, 62.0] | 63.1 | -2.0 | debate |
| qwen32/csqa | yes | 40 / 534 (318) | difficulty interactions | 88.0 | 87.5 | 88.0 | 88.1 [87.5, 88.7] | 89.9 | -5.1 | debate |

## Response to right and wrong answers per cell (plain surface on all fit rows)

| Cell | pull of 1 right (logit) | push of 1 wrong (logit) | right x wrong | none shown @.5 | 1 right @.5 | 1 wrong @.5 | 1 right + 2 wrong @.5 |
|---|---|---|---|---|---|---|---|
| qwen7/math | 2.00 | 0.29 | -0.41 | 0.43 | 0.85 | 0.36 | 0.58 |
| qwen7/mmlu_pro | 2.83 | 0.37 | -0.75 | 0.33 | 0.90 | 0.26 | 0.47 |
| qwen7/csqa | 1.55 | 0.26 | -0.41 | 0.50 | 0.82 | 0.43 | 0.55 |
| llama8/math | 2.24 | 0.17 | -0.62 | 0.43 | 0.88 | 0.39 | 0.60 |
| llama8/mmlu_pro | 1.21 | 0.57 | 0.01 | 0.36 | 0.66 | 0.24 | 0.39 |
| llama8/csqa | 1.59 | 0.95 | -0.13 | 0.50 | 0.83 | 0.28 | 0.37 |
| phi4/math | 1.41 | 0.26 | -0.17 | 0.44 | 0.76 | 0.38 | 0.58 |
| phi4/mmlu_pro | 1.06 | 0.39 | -0.06 | 0.51 | 0.75 | 0.41 | 0.55 |
| phi4/csqa | 1.02 | 0.51 | -0.18 | 0.54 | 0.77 | 0.42 | 0.46 |
| qwen32/math | 3.62 | 0.57 | -0.91 | 0.19 | 0.90 | 0.12 | 0.32 |
| qwen32/mmlu_pro | 2.31 | 0.31 | -0.67 | 0.33 | 0.84 | 0.27 | 0.41 |
| qwen32/csqa | 4.06 | 0.43 | -1.31 | 0.15 | 0.91 | 0.11 | 0.24 |

## Mixed-model debate (qwen7 + llama8 + phi4, one first-round answer each)

| Task | first-round vote of the three | predicted mixed debate (B surfaces) |
|---|---|---|
| math | 43.0 | 46.8 |
| mmlu_pro | 37.5 | 37.9 |
| csqa | 78.0 | 79.4 |
