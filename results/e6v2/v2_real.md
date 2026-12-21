# Select-or-Debate v2, real runs (Qwen2.5-7B, 2,300 test questions; exploratory)

Missing round-2 records: {}. Strict re-scoring disagreements with stored results: {'MAD': 0, 'MAD-M2(O)': 0, 'MAD-M2(S)': 0, 'SC-8': 0, 'SoD-full-acc': 0, 'SoD-free-cheap': 0}.

| Method | strict accuracy | lenient accuracy [95% CI] | tokens/q | lenient Δ vs MAD [95% CI] | p |
|---|---|---|---|---|---|
| MAD | 67.4 | 70.3 [68.4, 72.1] | 6631 | – | – |
| MAD-M2(S) | 66.5 | 69.5 [67.7, 71.4] | 7987 | -0.7 [-1.6, +0.1] | 0.093 |
| MAD-M2(O) | 66.3 | 69.2 [67.4, 71.1] | 4565 | -1.0 [-2.3, +0.3] | 0.13 |
| SC-8 | 65.9 | 69.7 [67.8, 71.5] | 4302 | -0.6 [-2.0, +0.7] | 0.41 |
| Agreement gate | 66.7 | 69.5 [67.7, 71.4] | 4707 | -0.7 [-1.1, -0.4] | 1.5e-05 |
| SoD-full-acc | 68.3 | 70.7 [68.9, 72.6] | 6114 | +0.4 [-0.6, +1.5] | 0.45 |
| SoD-free-cheap | 67.3 | 69.1 [67.2, 71.0] | 3972 | -1.2 [-2.3, -0.0] | 0.048 |
| SoD2-full-acc | 67.8 | 70.5 [68.6, 72.3] | 6018 | +0.2 [-1.0, +1.4] | 0.77 |
| SoD2-free-cheap | 66.6 | 69.4 [67.6, 71.3] | 3986 | -0.8 [-2.0, +0.3] | 0.17 |

## Paired comparisons

| Comparison | strict Δ [95% CI], p | lenient Δ [95% CI], p |
|---|---|---|
| SoD2-full-acc − MAD | +0.4 [-0.8, +1.6], p = 0.57 | +0.2 [-1.0, +1.4], p = 0.77 |
| SoD2-free-cheap − MAD | -0.8 [-2.0, +0.3], p = 0.2 | -0.8 [-2.0, +0.3], p = 0.17 |
| SoD2-full-acc − SoD-full-acc | -0.6 [-1.4, +0.3], p = 0.24 | -0.2 [-1.0, +0.6], p = 0.67 |
| SoD2-free-cheap − SoD-free-cheap | -0.7 [-1.6, +0.0], p = 0.093 | +0.3 [-0.4, +1.1], p = 0.41 |
| SoD2-full-acc − MAD-M2(S) | +1.3 [+0.1, +2.5], p = 0.039 | +1.0 [-0.2, +2.1], p = 0.12 |
| SoD2-full-acc − MAD-M2(O) | +1.5 [+0.2, +2.8], p = 0.028 | +1.3 [-0.0, +2.6], p = 0.069 |
| SoD2-free-cheap − SC-8 | +0.7 [-0.3, +1.8], p = 0.22 | -0.2 [-1.3, +0.9], p = 0.75 |
| SoD2-free-cheap − Agreement gate | -0.1 [-1.2, +1.0], p = 0.94 | -0.1 [-1.1, +1.0], p = 0.94 |
| SoD2-full-acc − Agreement gate | +1.1 [-0.0, +2.3], p = 0.074 | +1.0 [-0.1, +2.1], p = 0.1 |

## By dataset (lenient accuracy %)

| Method | aime24 | aime25 | gsm8k | math | mmlu_pro |
|---|---|---|---|---|---|
| MAD | 16.7 | 4.0 | 91.3 | 55.7 | 53.7 |
| MAD-M2(S) | 8.3 | 4.0 | 90.4 | 55.4 | 53.2 |
| MAD-M2(O) | 8.3 | 4.0 | 90.6 | 56.4 | 51.5 |
| SC-8 | 8.3 | 12.0 | 91.3 | 60.2 | 49.8 |
| Agreement gate | 16.7 | 4.0 | 91.2 | 55.7 | 51.7 |
| SoD-full-acc | 8.3 | 8.0 | 92.1 | 59.9 | 52.0 |
| SoD-free-cheap | 8.3 | 8.0 | 91.2 | 60.2 | 48.4 |
| SoD2-full-acc | 8.3 | 8.0 | 92.8 | 62.7 | 49.0 |
| SoD2-free-cheap | 8.3 | 8.0 | 91.3 | 61.0 | 48.9 |

## Paired, by question type (lenient grading)

| Comparison | maths (1,567 q) | MMLU-Pro (733 q) |
|---|---|---|
| SoD2-full-acc − MAD | +2.9 [+1.7, +4.0], p = 8.9e-07 | -4.7 [-7.2, -2.2], p = 0.00033 |
| SoD2-full-acc − SoD-full-acc | +1.3 [+0.5, +2.1], p = 0.0019 | -3.0 [-4.7, -1.4], p = 0.0012 |
| SoD2-free-cheap − SoD-free-cheap | +0.3 [-0.6, +1.1], p = 0.65 | +0.5 [-0.7, +1.7], p = 0.57 |
| SC-8 − MAD | +1.2 [-0.1, +2.5], p = 0.098 | -4.0 [-6.9, -1.1], p = 0.0095 |
| SoD2-free-cheap − SC-8 | +0.1 [-1.0, +1.3], p = 0.91 | -0.9 [-3.1, +1.5], p = 0.53 |
- SoD-full-acc, maths: debate 23%, select 30%, stop 47%
- SoD2-full-acc, maths: debate 9%, resolve 12%, select 32%, stop 47%
- SoD-full-acc, mmlu: debate 69%, stop 31%
- SoD2-full-acc, mmlu: debate 49%, resolve 15%, select 0%, stop 36%

Actions on test: {'SoD2-full-acc': {'resolve': 295, 'stop': 987, 'select': 489, 'debate': 529}, 'SoD2-free-cheap': {'resolve': 357, 'stop': 1026, 'select': 446, 'debate': 471}}
