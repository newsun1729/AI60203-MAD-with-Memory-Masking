# E10: step-level masking with a maths verifier (pre-registered)

Qwen2.5-7B, old test split, maths (1493 questions; 823 where a mask changes the context; 0 dropped for missing records). Verifier threshold 0.5, fixed in advance. Accuracy %.

| Method | all maths | GSM8K | MATH | AIME | questions a mask changes |
|---|---|---|---|---|---|
| Single answer | 66.3 | 75.2 | 50.3 | 6.1 | 46.5 |
| Vote of 8 | 80.4 | 91.3 | 60.1 | 10.2 | 68.2 |
| Plain debate (MAD) | 79.2 | 91.3 | 55.8 | 10.2 | 66.7 |
| M²(O), paper | 78.8 | 90.6 | 56.6 | 6.1 | 65.4 |
| M²(S), paper | 78.4 | 90.4 | 55.6 | 6.1 | 65.1 |
| V: hide answers with a bad step | 81.3 | 92.6 | 60.9 | 6.1 | 70.5 |
| S: keep steps before the first bad one | 81.7 | 93.2 | 59.8 | 12.2 | 71.2 |

## Pre-registered tests (paired bootstrap 95% CI; exact McNemar p; Holm over the three)

| Test | difference (points) [95% CI] | only A right | only B right | p | Holm p |
|---|---|---|---|---|---|
| S vs MAD | +2.5 [+1.3, +3.6] | 58 | 21 | 3.76e-05 | 0.000113 |
| S vs V | +0.4 [-0.6, +1.4] | 32 | 26 | 0.512 | 0.512 |
| V vs MAD | +2.1 [+0.9, +3.3] | 60 | 29 | 0.00134 | 0.00267 |

## For reference (not part of the tests)

| Comparison | difference [95% CI] | p |
|---|---|---|
| M2(O) vs MAD | -0.4 [-1.7, +0.9] | 0.606 |
| M2(S) vs MAD | -0.9 [-1.8, +0.0] | 0.0789 |
| S vs SC-8 | +1.3 [+0.0, +2.7] | 0.067 |

## What the step mask did to the 3 answers per question

| Answer | count |
|---|---|
| no bad step | 3031 |
| cut in the middle | 682 |
| only the final answer bad | 572 |
| first step bad (hidden) | 194 |
