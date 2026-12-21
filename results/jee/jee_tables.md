# JEEBench (Qwen2.5-7B-Instruct-AWQ, 515 questions)

Accuracy = official partial-credit score (%), Marks = JEE-Advanced exam marks summed per split (max 3/4 per question; negative marking on MCQ / multi). 95% bootstrap CIs.

| Method | Acc all | Acc test (22-23) | Marks cal | Marks test | Abstain % | Tokens/q |
|---|---|---|---|---|---|---|
| CoT | 28.7 [25.1, 32.4] | 23.7 [17.1, 30.6] | 216 | 33 | 0.8 | 807 |
| SC-3 (R1 vote) | 30.3 [26.7, 34.1] | 25.2 [18.3, 32.2] | 240 | 41 | 0.8 | 2382 |
| SC-8 | 32.9 [29.0, 36.7] | 24.3 [17.6, 31.3] | 296 | 38 | 0.4 | 6384 |
| MAD | 30.7 [27.0, 34.5] | 23.2 [16.5, 30.2] | 252 | 29 | 0.8 | 4726 |
| M2(O) | 31.7 [27.9, 35.4] | 26.3 [19.2, 33.6] | 270 | 46 | 0.8 | 4806 |
| M2(S) | 33.4 [29.6, 37.3] | 26.1 [19.1, 33.3] | 284 | 48 | 0.6 | 4804 |

## Paired comparisons (strict correctness, all 515)

| Comparison | Diff (pts) | 95% CI | McNemar p |
|---|---|---|---|
| M2(O) − MAD | +0.0 | [-3.1, +3.1] | 1 (33/33) |
| M2(S) − MAD | +2.7 | [+0.2, +5.2] | 0.0436 (28/14) |
| MAD − SC-3 (R1 vote) | +0.8 | [-2.1, +3.7] | 0.694 (31/27) |
| SC-8 − MAD | +1.6 | [-1.6, +4.7] | 0.403 (39/31) |

## By question type (accuracy %)

| Method | Integer | MCQ | MCQ(multiple) | Numeric |
|---|---|---|---|---|
| CoT | 29.3 | 42.7 | 26.9 | 19.7 |
| SC-3 (R1 vote) | 30.5 | 40.9 | 29.7 | 22.6 |
| SC-8 | 31.7 | 41.8 | 31.3 | 28.5 |
| MAD | 26.8 | 41.8 | 30.6 | 24.1 |
| M2(O) | 34.1 | 46.4 | 30.1 | 20.4 |
| M2(S) | 34.1 | 42.7 | 33.9 | 24.8 |
