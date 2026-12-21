# E6. Select-or-Debate, real runs (Qwen2.5-7B, test split, 2,300 questions)

Policies and thresholds chosen on the cal split only. Tokens = measured input+output per question, including P(True) and program passes for the 'full' combiner.

Missing round-2 records: {}

| Method | accuracy % [95% CI] | tokens/q | Δ vs MAD (pp) [95% CI] | McNemar p |
|---|---|---|---|---|
| MAD | 67.4 [65.6, 69.3] | 6631 | – | – |
| MAD-M2(S) | 66.5 [64.6, 68.4] | 7987 | -0.9 [-1.7, -0.1] | 0.0354 |
| MAD-M2(O) | 66.3 [64.4, 68.2] | 4565 | -1.1 [-2.4, +0.2] | 0.0961 |
| SC-8 | 65.9 [64.0, 67.8] | 4302 | -1.5 [-2.9, -0.2] | 0.0296 |
| CoT-SC | 64.6 [62.6, 66.5] | 3228 | -2.8 [-4.1, -1.5] | 2.67e-05 |
| CW-vote(6) | 64.3 [62.4, 66.3] | 3228 | -3.0 [-4.4, -1.7] | 2.1e-05 |
| Vote-R1(3) | 59.9 [57.9, 61.9] | 1615 | -7.5 [-8.9, -6.1] | 4.89e-27 |
| SoD-free-cheap | 67.3 [65.4, 69.3] | 3972 | -0.0 [-1.2, +1.1] | 1 |
| SoD-free-cheap [ablation: last-round vote] | 66.6 [64.7, 68.5] | 3972 | -0.8 [-1.9, +0.3] | 0.158 |
| SoD-free-cheap [ablation: plain vote, both rounds] | 66.0 [64.1, 68.0] | 3972 | -1.3 [-2.4, -0.2] | 0.0185 |
| SoD-full-acc | 68.3 [66.5, 70.3] | 6114 | +1.0 [-0.0, +2.0] | 0.084 |
| SoD-full-acc [ablation: confidence tags, no mask, last-round vote] | 67.9 [66.0, 69.8] | 6114 | +0.5 [-0.4, +1.4] | 0.319 |
| SoD-full-acc [ablation: last-round vote] | 67.7 [65.8, 69.7] | 6114 | +0.3 [-0.6, +1.2] | 0.555 |
| SoD-full-acc [ablation: plain vote, both rounds] | 67.1 [65.2, 69.0] | 6114 | -0.3 [-1.3, +0.7] | 0.597 |

## Pre-registered primary comparisons 3-4 (Select-or-Debate vs confidence-weighted vote, vs M2), Holm over 6

| Comparison | Δ (pp) [95% CI] | A-only / B-only | McNemar p | Holm p |
|---|---|---|---|---|
| SoD-full-acc vs CW-vote(6) | +4.0 [+2.7, +5.3] | 164/72 | 1.98e-09 | 1.19e-08 |
| SoD-full-acc vs MAD-M2(S) | +1.9 [+0.7, +3.0] | 109/66 | 0.00143 | 0.00571 |
| SoD-full-acc vs MAD-M2(O) | +2.1 [+0.8, +3.4] | 142/94 | 0.00215 | 0.00645 |
| SoD-free-cheap vs CW-vote(6) | +3.0 [+1.9, +4.2] | 129/60 | 5.73e-07 | 2.87e-06 |
| SoD-free-cheap vs MAD-M2(S) | +0.9 [-0.3, +2.1] | 112/92 | 0.183 | 0.244 |
| SoD-free-cheap vs MAD-M2(O) | +1.1 [-0.2, +2.4] | 133/108 | 0.122 | 0.244 |

## By dataset (accuracy %)

| Method | aime24 | aime25 | gsm8k | math | mmlu_pro |
|---|---|---|---|---|---|
| MAD | 16.7 | 4.0 | 91.3 | 55.7 | 45.5 |
| MAD-M2(S) | 8.3 | 4.0 | 90.4 | 55.4 | 44.5 |
| MAD-M2(O) | 8.3 | 4.0 | 90.6 | 56.4 | 43.1 |
| SC-8 | 8.3 | 12.0 | 91.3 | 60.2 | 39.0 |
| CW-vote(6) | 8.3 | 8.0 | 90.4 | 58.7 | 36.7 |
| SoD-full-acc | 8.3 | 8.0 | 92.1 | 59.9 | 45.3 |
| SoD-free-cheap | 8.3 | 8.0 | 91.2 | 60.2 | 43.4 |
