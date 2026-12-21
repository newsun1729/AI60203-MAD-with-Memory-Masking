# Select-or-Debate v3 on fresh questions (pre-registered confirmation)

1000 questions never used before in this project: {'math': 600, 'mmlu_pro': 400}. Missing: {'pool': 0, 'mad': 0, 'prm': 0, 'dropped': 0}.
Policy and combiner frozen in results/e6v3/policy.json before these questions were generated (notes/preregistration_v3.md). Lenient MMLU-Pro grading is primary.

## All fresh questions (primary: SoD3-acc − MAD)

| Method | accuracy (lenient) | tokens/q | Δ vs MAD [95% CI] | p |
|---|---|---|---|---|
| MAD | 56.4 | 8738 | – | – |
| SC-8 | 56.2 | 5400 | -0.2 [-2.3, +1.8] | 0.92 |
| Agreement gate | 56.2 | 6516 | -0.2 [-0.5, +0.0] | 0.5 |
| SoD3-acc | 57.1 | 7059 | +0.7 [-0.7, +2.1] | 0.4 |
- SoD3-acc actions: debate 46%, resolve 2%, select 35%, stop 18%

## math only

| Method | accuracy (lenient) | tokens/q | Δ vs MAD [95% CI] | p |
|---|---|---|---|---|
| MAD | 59.3 | 8985 | – | – |
| SC-8 | 62.2 | 5273 | +2.8 [+0.3, +5.3] | 0.036 |
| Agreement gate | 59.3 | 6950 | +0.0 [+0.0, +0.0] | 1 |
| SoD3-acc | 61.5 | 7950 | +2.2 [+0.7, +3.8] | 0.011 |
- SoD3-acc actions: debate 42%, select 58%

## mmlu_pro only

| Method | accuracy (lenient) | tokens/q | Δ vs MAD [95% CI] | p |
|---|---|---|---|---|
| MAD | 52.0 | 8367 | – | – |
| SC-8 | 47.2 | 5591 | -4.8 [-8.2, -1.5] | 0.0094 |
| Agreement gate | 51.5 | 5866 | -0.5 [-1.2, +0.0] | 0.5 |
| SoD3-acc | 50.5 | 5723 | -1.5 [-4.0, +1.0] | 0.34 |
- SoD3-acc actions: debate 52%, resolve 4%, stop 44%

## Pre-registered secondary comparisons (Holm over 3)

| Comparison | Δ [95% CI] | p | Holm p |
|---|---|---|---|
| SoD3-acc − MAD, MATH | +2.2 [+0.7, +3.8] | 0.011 | 0.032 |
| SoD3-acc − MAD, MMLU-Pro | -1.5 [-4.0, +1.0] | 0.34 | 0.69 |
| SoD3-acc − SC-8, all | +0.9 [-1.0, +2.8] | 0.41 | 0.69 |

## Addendum comparisons A1-A3 (Holm over 3)

| Comparison | Δ [95% CI] | p | Holm p |
|---|---|---|---|
| A1: SoD3 maths + MAD on MMLU-Pro − MAD, all | +1.3 [+0.4, +2.3] | 0.011 | 0.028 |
| A2: MAD − SC-8, MMLU-Pro | +4.8 [+1.5, +8.2] | 0.0094 | 0.028 |
| A3: MAD − SC-8, MATH | -2.8 [-5.3, -0.3] | 0.036 | 0.036 |
- SoD3 maths + MAD on MMLU-Pro: 57.7% at 8117 tok/q

## Official (strict) grading, for reference

- MAD: 53.2%
- SC-8: 51.6%
- SoD3-acc: 54.5%
