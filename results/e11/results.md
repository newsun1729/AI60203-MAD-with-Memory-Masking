# E11 (exploratory): skip when confident, mask the rest with the maths verifier

Qwen2.5-7B, the 1493 maths questions of the old test split used by E10 (GSM8K, MATH, AIME). Existing records only; nothing tuned. Exploratory: this split was used before by both parents (Part 6 and E10). Accuracy %.

| Method | accuracy [95% CI] | GSM8K | MATH | AIME | tokens per question | debates run |
|---|---|---|---|---|---|---|
| Single answer | 66.3 [63.9, 68.7] | 75.2 | 50.3 | 6.1 | 458 | 0% |
| Vote of 8 | 80.4 [78.4, 82.3] | 91.3 | 60.1 | 10.2 | 3,660 | 0% |
| Plain debate (MAD) | 79.2 [77.2, 81.3] | 91.3 | 55.8 | 10.2 | 5,765 | 100% |
| S: step mask (E10) | 81.7 [79.8, 83.7] | 93.2 | 59.8 | 12.2 | 6,458 | 100% |
| Select-or-Debate v2 (Part 6) | 82.0 [80.0, 84.0] | 92.8 | 62.6 | 8.2 | 5,516 | 9% |
| Verifier picks one of 3 (no debate) | 80.2 [78.2, 82.2] | 90.9 | 60.9 | 6.1 | 2,753 | 0% |
| Skip if all 3 agree and pass the verifier; else S | 81.7 [79.8, 83.7] | 93.2 | 59.8 | 12.2 | 5,148 | 62% |
| Select-or-Debate v2, with S for its debates | 81.9 [80.0, 83.9] | 92.9 | 61.9 | 8.2 | 5,566 | 9% |

## Paired differences (bootstrap 95% CI; McNemar p; no correction, exploratory)

| Comparison | difference (points) [95% CI] | p |
|---|---|---|
| Select-or-Debate v2, with S for its debates − Plain debate (MAD) | +2.7 [+1.5, +3.9] | 8.6e-06 |
| Select-or-Debate v2, with S for its debates − Select-or-Debate v2 (Part 6) | -0.1 [-0.8, +0.5] | 0.84 |
| Select-or-Debate v2, with S for its debates − S: step mask (E10) | +0.2 [-0.7, +1.1] | 0.78 |
| Select-or-Debate v2, with S for its debates − Vote of 8 | +1.5 [+0.4, +2.7] | 0.011 |
| Skip if all 3 agree and pass the verifier; else S − S: step mask (E10) | +0.0 [+0.0, +0.0] | 1 |
| Verifier picks one of 3 (no debate) − S: step mask (E10) | -1.5 [-2.8, -0.3] | 0.023 |
| Verifier picks one of 3 (no debate) − Plain debate (MAD) | +0.9 [-0.5, +2.3] | 0.21 |
| Select-or-Debate v2 (Part 6) − S: step mask (E10) | +0.3 [-0.8, +1.5] | 0.65 |

SoD2 actions on these questions: debate 134 (9%), resolve 174 (12%), select 485 (32%), stop 700 (47%). Verified agreement skips 566 questions (38%).
