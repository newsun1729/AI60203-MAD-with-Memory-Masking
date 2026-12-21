# When does debate beat a vote? Condition from the measured surface

gain(p) = rescue(p) − loss(p): expected accuracy of debate minus the first-round vote of three, for a question where one first-round answer is right with probability p. From predictor C (fitted on E8 data). Points.

The vote of 8 is modelled the same way: SC-8(p) = sum over n of Binomial(n; 8, p) g8(n), with g8(n) the rate at which the vote of 8 is right when n of the 8 answers are right (counted on E8 first rounds). How the vote behaves:

| Task | vote of 3 right with c = 0, 1, 2, 3 right | vote of 8 right with n = 1, 2, 3, 4, 5 right |
|---|---|---|
| math | 0%, 28%, 99%, 100% | 8%, 62%, 86%, 99%, 100% |
| mmlu_pro | 0%, 17%, 100%, 100% | 0%, 13%, 55%, 87%, 100% |
| csqa | 0%, 15%, 100%, 100% | 0%, 2%, 29%, 86%, 100% |

| Cell | debate beats the first vote of 3 for p in | gain over vote of 3 at p = 0.3 / 0.5 / 0.7 | debate beats the vote of 8 for p in | gain over vote of 8 at p = 0.1 / 0.3 / 0.5 / 0.7 |
|---|---|---|---|---|
| qwen7/math | 0.12–0.98 | +11.9 / +17.4 / +11.1 | never | -6.5 / -15.7 / -11.9 / -4.5 |
| qwen7/mmlu_pro | 0.02–0.94 | +6.4 / +6.1 / +3.4 | 0.02–0.30 | +6.8 / +0.1 / -11.0 / -10.1 |
| qwen7/csqa | 0.02–0.78 | +3.7 / +3.2 / +1.1 | 0.02–0.38 | +7.2 / +6.7 / -7.4 / -11.3 |
| llama8/math | 0.04–0.94 | +21.4 / +22.2 / +11.5 | never | -0.9 / -6.1 / -7.1 / -4.1 |
| llama8/mmlu_pro | 0.02–0.78 | +8.1 / +6.4 / +2.0 | 0.02–0.32 | +7.9 / +1.8 / -10.7 / -11.5 |
| llama8/csqa | 0.02–0.20 | -0.6 / -2.4 / -3.4 | 0.02–0.32 | +5.4 / +2.4 / -13.0 / -15.8 |
| phi4/math | 0.02–0.88 | +20.8 / +17.6 / +7.9 | 0.02–0.18 | +5.0 / -6.7 / -11.7 / -7.7 |
| phi4/mmlu_pro | 0.02–0.92 | +10.7 / +11.1 / +6.2 | 0.02–0.36 | +7.4 / +4.3 / -6.0 / -7.3 |
| phi4/csqa | 0.02–0.80 | +8.3 / +6.8 / +2.3 | 0.02–0.44 | +9.9 / +11.3 / -3.8 / -10.1 |

## Check: measured vs predicted gain by difficulty, E8 held-out (the data C was fitted on: a consistency check)

Each cell: measured / predicted debate minus first-round vote, points (n questions).

| Cell | p 0.0-0.2 | p 0.2-0.4 | p 0.4-0.6 | p 0.6-0.8 | p 0.8-1.0 |
|---|---|---|---|---|---|
| qwen7/math | +12 / +0 (60) | +0 / +13 (22) | +7 / +17 (14) | +0 / +12 (32) | +0 / +2 (72) |
| qwen7/mmlu_pro | +12 / +4 (94) | +4 / +6 (24) | +15 / +6 (13) | -8 / +4 (24) | +0 / +0 (45) |
| qwen7/csqa | +9 / +2 (23) | +19 / +4 (16) | +0 / +3 (6) | -6 / +2 (35) | -2 / -1 (120) |
| llama8/math | +10 / +5 (117) | +36 / +22 (39) | +20 / +22 (15) | +0 / +14 (23) | +0 / +3 (6) |
| llama8/mmlu_pro | +8 / +5 (108) | +11 / +8 (35) | +0 / +6 (12) | +0 / +3 (24) | +0 / -1 (21) |
| llama8/csqa | +4 / +1 (24) | +4 / -1 (24) | +0 / -2 (11) | -7 / -3 (27) | -3 / -2 (114) |
| phi4/math | +12 / +10 (93) | +26 / +21 (47) | +24 / +18 (17) | +15 / +10 (33) | -10 / +0 (10) |
| phi4/mmlu_pro | +9 / +4 (89) | +11 / +11 (46) | +22 / +11 (9) | -4 / +7 (28) | -4 / +1 (28) |
| phi4/csqa | +12 / +5 (32) | -4 / +8 (26) | +21 / +7 (19) | -6 / +3 (53) | -1 / -1 (70) |

Bins with at least 10 questions: correlation of measured and predicted gain r = 0.63; same sign in 25 of 42.

## Check: measured vs predicted gain by difficulty, E9 new questions (out of sample)

Each cell: measured / predicted debate minus first-round vote, points (n questions).

| Cell | p 0.0-0.2 | p 0.2-0.4 | p 0.4-0.6 | p 0.6-0.8 | p 0.8-1.0 |
|---|---|---|---|---|---|
| qwen7/math | +1 / -0 (69) | +18 / +13 (17) | +18 / +17 (11) | +7 / +13 (30) | -1 / +2 (73) |
| qwen7/mmlu_pro | +13 / +4 (79) | +11 / +6 (27) | -7 / +6 (15) | +4 / +4 (27) | -2 / +0 (52) |
| qwen7/csqa | +0 / +2 (25) | +0 / +4 (16) | +29 / +3 (14) | +6 / +1 (32) | +0 / -1 (113) |
| llama8/math | +0 / +5 (105) | +27 / +22 (37) | +38 / +22 (16) | -12 / +13 (17) | +0 / +4 (12) |
| llama8/mmlu_pro | -1 / +5 (90) | +10 / +8 (30) | +9 / +6 (23) | +0 / +3 (23) | +0 / -1 (21) |
| llama8/csqa | +5 / +1 (38) | +21 / -1 (19) | +0 / -2 (11) | -5 / -3 (21) | -1 / -2 (111) |

Bins with at least 10 questions: correlation of measured and predicted gain r = 0.57; same sign in 15 of 30.
