# E12: retuned MMLU-Pro rule on test questions (pre-registered)

Test: 400 new MMLU-Pro questions (0 missing a record, dropped) and 400 fresh questions from version 3's test. Lenient grading. Policy frozen in results/e12/policy.json.

| Method | all test | new 400 | version 3's fresh 400 | tokens/q | actions |
|---|---|---|---|---|---|
| MAD | 51.2 | 50.5 | 52.0 | 8,519 | MAD 100% |
| SC-8 | 47.4 | 47.5 | 47.2 | 5,732 | SC-8 100% |
| Agreement gate | 50.4 | 49.2 | 51.5 | 6,065 | Agreement gate 100% |
| Version 3 | 48.5 | 46.5 | 50.5 | 5,975 | debate 54%, resolve 5%, stop 41% |
| Retuned | 47.5 | 46.0 | 49.0 | 5,446 | debate 44%, resolve 15%, select 0%, stop 41% |

## Pre-registered comparisons (paired bootstrap 95% CI; McNemar p)

| Comparison | points [95% CI] | p |
|---|---|---|
| H1: retuned − MAD | -3.8 [-5.8, -1.8] | 0.00036 |
| H2: retuned − version 3 | -1.0 [-2.1, +0.1] | 0.13 |
| H3: retuned − SC-8 | +0.1 [-2.0, +2.2] | 1 |
| retuned − MAD, strict grading | -2.9 [-5.1, -0.6] | 0.014 |

H1 (non-inferiority, margin 2 points): lower bound -5.8 → not shown; tokens 36% below MAD.

H2 and H3 Holm-corrected over the two: H2 p = 0.27, H3 p = 1.

## Where the loss comes from (exploratory, after scoring; same 800 test questions)

| Variant | accuracy | − MAD [95% CI] | p |
|---|---|---|---|
| Always debate, but finish with version 3's weighted vote over both rounds | 49.0 | -2.2 [-3.9, -0.8] | 0.0079 |
| Stop when the three agree and the top score is ≥ 0.5, else debate with debate's own vote | 50.4 | -0.9 [-1.6, -0.2] | 0.016 |

The weighted vote over both rounds (designed on maths) lets round-1 answers outvote debate's corrections on MMLU-Pro; the stop rule alone costs about 1 point for 25% fewer tokens. The same pattern held on the tuning questions (MAD 52.3, weighted vote over both rounds 50.4, stop rule then debate's own vote 51.0).
