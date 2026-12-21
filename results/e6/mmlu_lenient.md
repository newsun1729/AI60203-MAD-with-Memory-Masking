# MMLU-Pro lenient regrade (audit)

Pool answers (1,000 questions × 8): {'letter': 6742, 'exact': 1095, 'contain': 36, 'unmapped': 127} — 14.1% of answers recovered from option text, 1.6% still unmapped. Round-2 answers (MAD/M2): {'letter': 7851, 'exact': 1011, 'unmapped': 105, 'contain': 33}.

| Method | strict, all 1,000 | lenient, all 1,000 | Δ | strict, test | lenient, test |
|---|---|---|---|---|---|
| CoT | 35.7 | 44.5 | +8.8 | 36.7 | 46.4 |
| Vote-R1(3) | 36.0 | 45.5 | +9.5 | 36.4 | 46.8 |
| SC-8 | 38.5 | 48.9 | +10.4 | 39.0 | 49.8 |
| MAD | 44.8 | 52.5 | +7.7 | 45.5 | 53.7 |
| MAD-M2(O) | 42.8 | 50.6 | +7.8 | 43.1 | 51.5 |
| MAD-M2(S) | 44.5 | 52.6 | +8.1 | 44.5 | 53.2 |
| SoD-full-acc | – | – | – | 45.3 | 52.0 |
| SoD-free-cheap | – | – | – | 43.4 | 48.4 |

Test split: 806 MMLU-Pro questions. Lenient MAD vs lenient SoD-full-acc on test: -1.7 pp.
- E6 full test split, strict MMLU-Pro grading: SoD-full-acc − MAD = +1.0 [-0.0, +2.0], McNemar p = 0.084
- E6 full test split, lenient MMLU-Pro grading: SoD-full-acc − MAD = +0.4 [-0.6, +1.5], McNemar p = 0.447
- E6 full test split, strict MMLU-Pro grading: SoD-free-cheap − MAD = -0.0 [-1.2, +1.1], McNemar p = 1
- E6 full test split, lenient MMLU-Pro grading: SoD-free-cheap − MAD = -1.2 [-2.3, -0.0], McNemar p = 0.0478
