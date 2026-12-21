# Llama-3.1-8B: Select-or-Debate with Qwen-tuned combiner and thresholds (real runs)

All 499 questions (nothing tuned on Llama). Missing round-2 records: {}

| Method | accuracy % [95% CI] | tokens/q | Δ vs MAD (pp) [95% CI] | McNemar p |
|---|---|---|---|---|
| MAD | 57.3 [53.1, 61.5] | 10831 | – | – |
| MAD-M2(S) | 56.3 [52.1, 60.5] | 13492 | -1.0 [-3.8, +1.8] | 0.568 |
| MAD-M2(O) | 55.9 [51.5, 60.3] | 5737 | -1.4 [-4.6, +1.6] | 0.443 |
| SC-8 | 60.5 [56.3, 64.7] | 6538 | +3.2 [-0.2, +6.4] | 0.0722 |
| CoT-SC | 57.7 [53.3, 62.1] | 4965 | +0.4 [-3.0, +3.6] | 0.905 |
| CW-vote(6) | 54.5 [50.3, 58.9] | 4965 | -2.8 [-6.6, +0.8] | 0.165 |
| Vote-R1(3) | 52.3 [47.9, 56.7] | 2522 | -5.0 [-8.4, -1.8] | 0.00407 |
| CoT | 44.7 [40.3, 49.1] | 885 | -12.6 [-16.8, -8.6] | 1.42e-09 |
| SoD-free-cheap | 57.5 [53.3, 61.9] | 6316 | +0.2 [-2.8, +3.2] | 1 |
| SoD-free-acc | 57.1 [52.9, 61.5] | 9253 | -0.2 [-2.8, +2.2] | 1 |

| Comparison | Δ (pp) [95% CI] | A-only / B-only | McNemar p |
|---|---|---|---|
| SoD-free-cheap vs SC-8 | -3.0 [-5.6, -0.4] | 15/30 | 0.0357 |
| SoD-free-cheap vs MAD-M2(S) | +1.2 [-2.0, +4.4] | 38/32 | 0.55 |
| SoD-free-cheap vs MAD-M2(O) | +1.6 [-1.4, +4.6] | 34/26 | 0.366 |
| SoD-free-cheap vs CW-vote(6) | +3.0 [+0.0, +6.0] | 37/22 | 0.0674 |
| SoD-free-acc vs SC-8 | -3.4 [-6.0, -0.6] | 16/33 | 0.0213 |
| SoD-free-acc vs MAD-M2(S) | +0.8 [-2.0, +3.8] | 30/26 | 0.689 |
| SoD-free-acc vs MAD-M2(O) | +1.2 [-1.6, +4.0] | 28/22 | 0.48 |
| SoD-free-acc vs CW-vote(6) | +2.6 [-0.4, +5.8] | 40/27 | 0.142 |

| Method | aime24 | aime25 | gsm8k | math | mmlu_pro |
|---|---|---|---|---|---|
| MAD | 0.0 | 0.0 | 81.1 | 32.6 | 41.7 |
| SC-8 | 0.0 | 0.0 | 88.2 | 33.7 | 41.1 |
| SoD-free-cheap | 0.0 | 0.0 | 85.5 | 30.2 | 37.7 |
| SoD-free-acc | 0.0 | 0.0 | 83.8 | 30.2 | 38.9 |
