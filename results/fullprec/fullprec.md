# Full-precision check (GSM8K, 100 test-split questions × 8 samples, temperature 1.0)

| Model | single-sample acc % [95% CI] | SC-8 acc % [95% CI] | parse fail % | truncated % | output tokens |
|---|---|---|---|---|---|
| AWQ (all experiments) | 69.2 [63.2, 75.1] | 83.0 [75.0, 90.0] | 0.0 | 0.0 | 222 |
| fp16 | 63.7 [57.6, 69.9] | 80.0 [72.0, 88.0] | 0.0 | 0.0 | 182 |

fp16 − AWQ, single-sample accuracy (paired over questions): -5.5 pp [-10.4, -0.5]; SC-8: -3.0 pp [-11.0, +5.0], McNemar p = 0.629.
