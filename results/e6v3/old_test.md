# Select-or-Debate v3 on the old test split (2,300 questions; third look at this split)

## All test questions

| Method | accuracy (lenient) | tokens/q | Δ vs MAD [95% CI] | p |
|---|---|---|---|---|
| MAD | 70.3 | 6631 | – | – |
| SC-8 | 69.7 | 4302 | -0.6 [-2.0, +0.7] | 0.41 |
| Agreement gate | 69.5 | 4707 | -0.7 [-1.1, -0.4] | 1.5e-05 |
| SoD3-acc | 69.6 | 4943 | -0.7 [-1.6, +0.2] | 0.17 |
- SoD3-acc actions: debate 34%, resolve 1%, select 50%, stop 15%

## maths only

| Method | accuracy (lenient) | tokens/q | Δ vs MAD [95% CI] | p |
|---|---|---|---|---|
| MAD | 79.2 | 5786 | – | – |
| SC-8 | 80.4 | 3666 | +1.2 [-0.1, +2.5] | 0.098 |
| Agreement gate | 79.1 | 4100 | -0.1 [-0.2, +0.0] | 1 |
| SoD3-acc | 80.0 | 4503 | +0.8 [-0.1, +1.7] | 0.13 |
- SoD3-acc actions: debate 23%, select 77%

## mmlu only

| Method | accuracy (lenient) | tokens/q | Δ vs MAD [95% CI] | p |
|---|---|---|---|---|
| MAD | 53.7 | 8199 | – | – |
| SC-8 | 49.8 | 5481 | -4.0 [-6.9, -1.1] | 0.0095 |
| Agreement gate | 51.7 | 5833 | -2.0 [-3.0, -1.1] | 3.1e-05 |
| SoD3-acc | 50.2 | 5757 | -3.5 [-5.5, -1.5] | 0.00062 |
- SoD3-acc actions: debate 54%, resolve 3%, stop 43%
