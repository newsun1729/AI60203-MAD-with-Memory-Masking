# Prior-work baselines for Select-or-Debate (Qwen2.5-7B, test split, 2,300 questions)

Computed offline from the 8-answer pool and the MAD runs; tuned on the 567 cal questions only. MAD costs 6631 tokens/q on test.

| Method | accuracy % [95% CI] | tokens/q | Δ vs MAD (pp) [95% CI] | Δ vs SoD-full | Δ vs SoD-cheap |
|---|---|---|---|---|---|
| Agreement gate (stop if 3 agree, else MAD) | 66.7 [64.8, 68.6] | 4833 | -0.7 [-1.0, -0.4] | +1.7 [+0.7, +2.7] (p=0.0013) | +0.7 [-0.5, +1.8] (p=0.28) |
| DOWN-style gate (mean_conf >= 12.1), tuned for <= MAD cost | 67.4 [65.6, 69.3] | 6470 | +0.0 [-0.2, +0.2] | +1.0 [-0.1, +2.0] (p=0.086) | -0.0 [-1.2, +1.1] (p=1) |
| DOWN-style gate (ptrue >= 0.999), tuned for <= 60% of MAD cost | 64.7 [62.7, 66.7] | 4005 | -2.7 [-3.7, -1.7] | +3.7 [+2.5, +4.8] (p=7.4e-10) | +2.7 [+1.4, +4.0] (p=6.2e-05) |
| ESC, window 4, tuned for <= MAD cost | 65.9 [64.0, 67.8] | 3646 | -1.5 [-2.9, -0.2] | +2.5 [+1.3, +3.7] (p=0.00012) | +1.5 [+0.4, +2.6] (p=0.013) |
| ESC, window 4, tuned for <= 60% of MAD cost | 65.9 [64.0, 67.8] | 3646 | -1.5 [-2.9, -0.2] | +2.5 [+1.3, +3.7] (p=0.00012) | +1.5 [+0.4, +2.6] (p=0.013) |

Δ vs SoD columns are SoD minus the baseline (positive = Select-or-Debate ahead). Exploratory, not pre-registered.

## Cal-split frontier of the DOWN-style gate (best signal at each cost)

| signal | threshold | cal accuracy | cal tokens/q |
|---|---|---|---|
| repo_ppl | 0.657 | 51.0 | 562 |
| repo_ppl | 0.738 | 51.3 | 899 |
| ptrue | 3.18e-08 | 51.7 | 1224 |
| mean_conf | 7.24 | 52.2 | 1673 |
| lowest_group_conf | 4.89 | 52.6 | 1975 |
| ptrue | 0.00202 | 55.7 | 2256 |
| lowest_group_conf | 5.38 | 54.0 | 2621 |
| lowest_group_conf | 5.83 | 54.3 | 2989 |
| repo_ppl | 0.891 | 57.7 | 3345 |
| repo_ppl | 0.897 | 58.2 | 3649 |
| ptrue | 0.999 | 60.0 | 3961 |
| repo_ppl | 0.912 | 59.6 | 4296 |
| mean_conf | 10 | 59.8 | 4610 |
| lowest_group_conf | 7.45 | 58.2 | 4920 |
| mean_conf | 10.4 | 60.5 | 5198 |
| mean_conf | 10.6 | 61.2 | 5512 |
| mean_conf | 10.8 | 61.9 | 5791 |
| repo_ppl | 0.943 | 62.4 | 6117 |
| ptrue | 1 | 63.1 | 6415 |
| lowest_group_conf | 9.45 | 63.0 | 6661 |
| mean_conf | 13.5 | 63.7 | 6994 |
