# E8 results: predictions (written beforehand) vs measured

## Plain debate (MAD): measured vs predicted, per cell

| Cell | blind | n | measured MAD [95% CI] | pred. B [90%] | pred. A | pooled Qwen | Vote-R1(3) | SC-8 | MAD − SC-8 measured [95% CI] | pred. B − SC-8 |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen7/math | no | 200 | 62.5 [55.5, 69.0] | 60.1 [58.2, 62.1] | 62.8 | 63.7 | 58.5 | 65.0 | -2.5 [-7.0, +2.0] | -4.9 |
| qwen7/mmlu_pro | no | 200 | 45.5 [38.5, 52.5] | 44.1 [42.4, 45.9] | 41.8 | 47.5 | 39.5 | 41.0 | +4.5 [-0.5, +9.5] | +3.1 |
| qwen7/csqa | yes | 200 | 79.5 [74.0, 85.0] | 82.7 [80.8, 84.9] | 81.6 | 83.7 | 79.0 | 80.0 | -0.5 [-4.5, +3.5] | +2.7 |
| llama8/math | yes | 200 | 38.5 [31.5, 45.5] | 29.3 [27.4, 31.8] | 32.0 | 32.8 | 24.0 | 39.0 | -0.5 [-6.0, +5.0] | -9.7 |
| llama8/mmlu_pro | yes | 200 | 34.5 [28.0, 41.0] | 28.3 [26.7, 30.5] | 26.9 | 37.4 | 28.0 | 35.0 | -0.5 [-6.0, +5.0] | -6.7 |
| llama8/csqa | yes | 200 | 74.0 [68.0, 80.0] | 75.8 [74.5, 77.4] | 76.3 | 80.3 | 75.5 | 77.0 | -3.0 [-7.5, +1.5] | -1.2 |
| phi4/math | yes | 200 | 47.0 [40.0, 54.0] | 38.7 [36.2, 41.2] | 34.3 | 41.6 | 31.5 | 46.5 | +0.5 [-5.5, +6.5] | -7.8 |
| phi4/mmlu_pro | yes | 200 | 42.5 [35.5, 49.5] | 40.8 [38.4, 43.8] | 41.8 | 45.6 | 36.0 | 38.0 | +4.5 [-1.0, +10.0] | +2.8 |
| phi4/csqa | yes | 200 | 67.5 [61.0, 74.0] | 68.1 [65.7, 70.2] | 66.7 | 74.3 | 66.0 | 71.5 | -4.0 [-9.0, +1.0] | -3.4 |
| qwen32/math | yes | 200 | 78.0 [72.0, 83.5] | 76.1 [75.0, 77.5] | 75.6 | 79.7 | 76.0 | 80.5 | -2.5 [-6.0, +1.0] | -4.4 |
| qwen32/mmlu_pro | yes | 200 | 61.5 [54.5, 68.0] | 58.9 [56.8, 62.0] | 58.6 | 63.1 | 56.0 | 58.0 | +3.5 [-1.5, +9.0] | +0.9 |
| qwen32/csqa | yes | 200 | 88.0 [83.5, 92.5] | 88.1 [87.5, 88.7] | 88.0 | 89.9 | 87.5 | 88.0 | +0.0 [-3.0, +3.0] | +0.1 |

## H1 (primary): mean absolute error of predicted MAD accuracy over the 10 blind cells

| Predictor | MAE (points) | its MAE minus B's [95% CI] |
|---|---|---|
| B: full-design surface | 3.6 | – |
| A: E3-design surface | 3.8 | +0.2 [-0.1, +0.7] |
| pooled Qwen-7B surface (transfer) | 3.9 | +0.4 [-1.8, +1.9] |
| no change: debate = first-round vote of 3 | 5.4 | +1.9 [+0.6, +2.6] |

## H2 and H3: residual (measured − predicted MAD), multiple choice vs maths

| Model | MATH, A | MMLU-Pro, A | CSQA, A | MATH, B | MMLU-Pro, B | CSQA, B |
|---|---|---|---|---|---|---|
| qwen7 | -0.3 | +3.7 | -2.1 | +2.4 | +1.4 | -3.2 |
| llama8 | +6.5 | +7.6 | -2.3 | +9.2 | +6.2 | -1.8 |
| phi4 | +12.7 | +0.7 | +0.8 | +8.3 | +1.7 | -0.6 |
| qwen32 | +2.4 | +2.9 | +0.0 | +1.9 | +2.6 | -0.1 |

- H2: models where both multiple-choice residuals (A) exceed the MATH residual (A): 0 of 4.
- H3: mean |residual| on multiple-choice cells: A 2.5, B 2.2 points.

## H4: MAD-M2(O) (the paper's objective mask): measured vs predicted, per cell

| Cell | measured M2(O) | predicted M2(O) (B) | measured M2(O) − MAD [95% CI] | predicted M2(O) − MAD |
|---|---|---|---|---|
| qwen7/math | 59.5 | 59.7 | -3.0 [-7.5, +1.5] | -0.4 |
| qwen7/mmlu_pro | 42.5 | 39.9 | -3.0 [-8.5, +2.5] | -4.1 |
| qwen7/csqa | 79.5 | 80.0 | +0.0 [-4.0, +4.0] | -2.7 |
| llama8/math | 39.5 | 29.4 | +1.0 [-4.0, +6.5] | +0.1 |
| llama8/mmlu_pro | 33.0 | 28.0 | -1.5 [-7.0, +4.0] | -0.2 |
| llama8/csqa | 75.0 | 73.9 | +1.0 [-4.0, +6.0] | -1.9 |
| phi4/math | 43.0 | 37.9 | -4.0 [-10.0, +2.0] | -0.8 |
| phi4/mmlu_pro | 39.5 | 38.9 | -3.0 [-8.5, +2.5] | -1.9 |
| phi4/csqa | 68.5 | 68.9 | +1.0 [-4.5, +6.5] | +0.8 |
| qwen32/math | 76.5 | 74.8 | -1.5 [-5.5, +2.5] | -1.3 |
| qwen32/mmlu_pro | 57.5 | 56.9 | -4.0 [-9.0, +1.0] | -2.0 |
| qwen32/csqa | 85.0 | 82.9 | -3.0 [-6.0, +0.0] | -5.1 |
- Sign of M2(O) − MAD predicted correctly in 8 of 10 blind cells; MAE of predicted M2(O): 2.7 points.

## H5: mixed-model debate (qwen7 + llama8 + phi4)

| Task | n | measured mixed debate | predicted | first-round vote of the three | best single-model MAD | mixed − best MAD [95% CI] |
|---|---|---|---|---|---|---|
| math | 200 | 53.0 | 46.8 | 43.0 | qwen7 62.5 | -9.5 [-15.5, -4.0] |
| mmlu_pro | 200 | 42.5 | 37.9 | 37.5 | qwen7 45.5 | -3.0 [-9.0, +3.5] |
| csqa | 200 | 81.0 | 79.4 | 78.0 | qwen7 79.5 | +1.5 [-2.5, +6.0] |

## H6: predicted vs measured gain of debate over the vote of 8, and a router

- Pearson r between predicted and measured (MAD − SC-8) over 10 blind cells: 0.37
- Sign agreement: 7 of 10
- Router (debate where B predicts MAD > SC-8, else vote), mean over blind cells: 62.1%; always debate 61.1%; always vote 61.4%
