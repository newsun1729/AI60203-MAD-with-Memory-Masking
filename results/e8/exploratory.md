# E8 exploratory analysis (post hoc: after the pre-registered results were scored)

c = right answers among the three first-round answers shown to the round-2 agents. Accuracy %.

## Per-agent accuracy in round 2 vs debate (majority of 3), by c

| Cell | c | n | per-agent measured | per-agent predicted (B) | debate measured (official vote) | debate predicted (B, majority of 3 independent agents) | vote of 8 |
|---|---|---|---|---|---|---|---|
| qwen7/math | 0 | 60 | 9 | 2 | 8 | 1 | 8 |
| qwen7/math | 1 | 31 | 42 | 38 | 45 | 35 | 58 |
| qwen7/math | 2 | 29 | 87 | 95 | 90 | 99 | 93 |
| qwen7/math | 3 | 80 | 100 | 100 | 100 | 100 | 100 |
| qwen7/mmlu_pro | 0 | 94 | 9 | 4 | 10 | 1 | 0 |
| qwen7/mmlu_pro | 1 | 29 | 29 | 41 | 28 | 37 | 34 |
| qwen7/mmlu_pro | 2 | 24 | 81 | 96 | 88 | 99 | 83 |
| qwen7/mmlu_pro | 3 | 53 | 99 | 100 | 100 | 100 | 98 |
| qwen7/csqa | 0 | 25 | 9 | 14 | 12 | 6 | 4 |
| qwen7/csqa | 1 | 18 | 35 | 45 | 33 | 43 | 22 |
| qwen7/csqa | 2 | 39 | 85 | 92 | 87 | 98 | 95 |
| qwen7/csqa | 3 | 118 | 98 | 100 | 98 | 100 | 100 |
| llama8/math | 0 | 117 | 8 | 5 | 9 | 2 | 9 |
| llama8/math | 1 | 40 | 54 | 40 | 68 | 36 | 60 |
| llama8/math | 2 | 34 | 84 | 93 | 88 | 99 | 100 |
| llama8/math | 3 | 9 | 100 | 100 | 100 | 100 | 100 |
| llama8/mmlu_pro | 0 | 106 | 6 | 4 | 6 | 1 | 2 |
| llama8/mmlu_pro | 1 | 48 | 42 | 32 | 44 | 25 | 48 |
| llama8/mmlu_pro | 2 | 22 | 70 | 81 | 82 | 90 | 95 |
| llama8/mmlu_pro | 3 | 24 | 97 | 98 | 100 | 100 | 100 |
| llama8/csqa | 0 | 32 | 2 | 3 | 3 | 0 | 6 |
| llama8/csqa | 1 | 21 | 32 | 34 | 38 | 27 | 33 |
| llama8/csqa | 2 | 38 | 79 | 90 | 79 | 97 | 95 |
| llama8/csqa | 3 | 109 | 100 | 100 | 100 | 100 | 100 |
| phi4/math | 0 | 93 | 10 | 7 | 11 | 2 | 4 |
| phi4/math | 1 | 58 | 60 | 49 | 67 | 48 | 72 |
| phi4/math | 2 | 31 | 80 | 89 | 87 | 96 | 94 |
| phi4/math | 3 | 18 | 96 | 99 | 100 | 100 | 100 |
| phi4/mmlu_pro | 0 | 90 | 9 | 5 | 7 | 1 | 2 |
| phi4/mmlu_pro | 1 | 44 | 36 | 42 | 39 | 38 | 30 |
| phi4/mmlu_pro | 2 | 30 | 86 | 85 | 90 | 92 | 83 |
| phi4/mmlu_pro | 3 | 36 | 96 | 99 | 97 | 100 | 100 |
| phi4/csqa | 0 | 39 | 7 | 9 | 3 | 3 | 5 |
| phi4/csqa | 1 | 37 | 51 | 42 | 51 | 39 | 54 |
| phi4/csqa | 2 | 45 | 82 | 85 | 82 | 93 | 93 |
| phi4/csqa | 3 | 79 | 97 | 99 | 99 | 100 | 100 |
| qwen32/math | 0 | 34 | 2 | 2 | 3 | 0 | 6 |
| qwen32/math | 1 | 18 | 54 | 31 | 56 | 24 | 67 |
| qwen32/math | 2 | 19 | 88 | 97 | 84 | 100 | 95 |
| qwen32/math | 3 | 129 | 100 | 100 | 100 | 100 | 100 |
| qwen32/mmlu_pro | 0 | 64 | 9 | 7 | 9 | 2 | 0 |
| qwen32/mmlu_pro | 1 | 28 | 50 | 38 | 50 | 33 | 39 |
| qwen32/mmlu_pro | 2 | 26 | 86 | 92 | 85 | 98 | 88 |
| qwen32/mmlu_pro | 3 | 82 | 99 | 100 | 99 | 100 | 100 |
| qwen32/csqa | 0 | 18 | 0 | 0 | 0 | 0 | 0 |
| qwen32/csqa | 1 | 7 | 57 | 23 | 57 | 17 | 43 |
| qwen32/csqa | 2 | 26 | 86 | 98 | 88 | 100 | 92 |
| qwen32/csqa | 3 | 149 | 100 | 100 | 100 | 100 | 100 |

## Mean absolute error of predicted debate accuracy over the 10 blind cells

| Predictor | MAE (points) |
|---|---|
| B, majority of 3 independent agents (pre-registered) | 3.6 |
| B, no majority step: debate = mean per-agent accuracy (post hoc) | 2.6 |
| A, no majority step (post hoc) | 2.9 |
| no change: debate = first-round vote of 3 | 5.4 |

## Debate right with only one right agent (blind cells)

| Cell | debate measured | at least 2 of 3 agents right | points from questions with exactly one right agent |
|---|---|---|---|
| qwen7/csqa | 79.5 | 79.5 | 0.0 |
| llama8/math | 38.5 | 34.5 | 4.5 |
| llama8/mmlu_pro | 34.5 | 32.5 | 2.0 |
| llama8/csqa | 74.0 | 73.5 | 0.5 |
| phi4/math | 47.0 | 44.5 | 2.5 |
| phi4/mmlu_pro | 42.5 | 41.0 | 1.5 |
| phi4/csqa | 67.5 | 67.5 | 0.0 |
| qwen32/math | 78.0 | 77.5 | 0.5 |
| qwen32/mmlu_pro | 61.5 | 61.5 | 0.0 |
| qwen32/csqa | 88.0 | 88.0 | 0.0 |
