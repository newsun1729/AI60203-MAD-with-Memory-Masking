# E9 results: corrected debate model on new questions (pre-registered)

| Cell | n | measured debate | per-agent | pred. C | pred. B | B per agent | vote of 3 | SC-8 | debate − SC-8 measured | C − SC-8 |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen7/math | 200 | 60.0 | 59.7 | 60.2 | 57.9 | 57.8 | 56.5 | 62.0 | -2.0 [-5.5, +1.5] | -1.8 |
| qwen7/mmlu_pro | 200 | 54.0 | 51.8 | 49.8 | 49.8 | 51.4 | 48.0 | 51.0 | +3.0 [-2.5, +9.0] | -1.2 |
| qwen7/csqa | 200 | 78.0 | 78.0 | 75.5 | 80.2 | 80.0 | 75.0 | 77.5 | +0.5 [-3.0, +4.0] | -2.0 |
| llama8/math | 187 | 34.8 | 34.2 | 37.3 | 30.0 | 31.6 | 27.3 | 41.2 | -6.4 [-11.8, -1.6] | -3.9 |
| llama8/mmlu_pro | 187 | 36.9 | 36.7 | 37.7 | 32.8 | 34.5 | 34.8 | 39.0 | -2.1 [-7.0, +2.7] | -1.3 |
| llama8/csqa | 200 | 71.5 | 70.8 | 68.5 | 70.8 | 70.8 | 69.5 | 72.5 | -1.0 [-4.5, +2.5] | -4.0 |

## H1 (primary): per-question Brier score over all 1174 questions

| Predictor | Brier | its Brier minus C's [95% CI] |
|---|---|---|
| C: corrected model | 0.0722 | – |
| B: E8 surface, majority of 3 | 0.0769 | +0.0047 [+0.0008, +0.0085] |
| B per agent (E8 post hoc) | 0.0736 | +0.0014 [-0.0015, +0.0042] |
| no change: first-round vote of 3 | 0.1167 | +0.0445 [+0.0325, +0.0575] |

## H2 and H3: mean absolute error of predicted debate accuracy over the 6 cells

| Predictor | MAE (points) | its MAE minus C's [95% CI] |
|---|---|---|
| C: corrected model | 2.2 | – |
| B: E8 surface, majority of 3 | 3.0 | +0.8 [-1.5, +2.4] |
| B per agent (E8 post hoc) | 2.2 | +0.0 [-2.1, +1.6] |
| no change: first-round vote of 3 | 4.0 | +1.8 [-0.4, +3.5] |

## H4: does C tell when debate beats the vote of 8?

- Pearson r between predicted and measured (debate − SC-8) over 6 cells: 0.60
- Sign agreement: 4 of 6
- Router (debate where C predicts debate > SC-8, else vote): 57.2%; always debate 55.9%; always vote 57.2%
