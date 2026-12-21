# JEEBench with negative marking: abstention tuned on 2016-2021, scored on 2022-2023

Qwen2.5-7B-Instruct-AWQ. Exam marks (JEE-Advanced scheme: MCQ +3/-1, multi-correct +4/-2 or +1 per correct option on partial answers, Integer/Numeric +3/0). Abstention applies to the negatively marked types only. Thresholds (one per type) maximise cal marks; the test split has 139 questions, 77 of them negatively marked (max 264 marks on those). Detector = logistic combiner of log-prob signals and leave-one-out agreement over the 8 samples, out-of-fold on cal, cal-trained on test. 95% CIs: paired bootstrap over test questions.

| Method (answer, confidence) | AUROC test (neg-marked) | Cal marks: always / tuned | τ (MCQ, multi) | Test marks: always answer | Test marks: abstain | Δ [95% CI] | Test abstain % (neg-marked) | Neg-marked test marks: lost to wrong answers, always → abstain |
|---|---|---|---|---|---|---|---|---|
| SC-8, vote share (JEEBench) | 0.557 | 296 / 313 | 0.38, 0.25 | 38 | 32 | -6 [-24, +11] | 18 | -70 → -58 |
| SC-8, detector | 0.681 | 296 / 327 | 0.26, 0.18 | 38 | 43 | +5 [-12, +22] | 25 | -70 → -50 |
| SC-8 det-weighted vote, detector | 0.641 | 332 / 354 | 0.26, 0.13 | 47 | 50 | +3 [-8, +14] | 10 | -69 → -60 |
| MAD, round-2 agreement | 0.590 | 252 / 270 | 0.33, 0.33 | 29 | 34 | +5 [+0, +11] | 4 | -74 → -69 |
| MAD, pool vote share of its answer | 0.581 | 252 / 280 | 0.38, 0.25 | 29 | 29 | +0 [-26, +26] | 45 | -74 → -38 |
| M2(O), round-2 agreement | 0.566 | 270 / 278 | 0.00, 0.33 | 46 | 50 | +4 [+0, +10] | 3 | -69 → -65 |
| M2(O), pool vote share of its answer | 0.631 | 270 / 274 | 0.00, 0.00 | 46 | 48 | +2 [+0, +6] | 1 | -69 → -67 |
| M2(S), round-2 agreement | 0.557 | 284 / 293 | 0.00, 0.67 | 48 | 46 | -2 [-21, +16] | 19 | -69 → -53 |
| M2(S), pool vote share of its answer | 0.517 | 284 / 305 | 0.13, 0.25 | 48 | 49 | +1 [-22, +22] | 29 | -69 → -44 |

Per-option voting for multi-correct (keep each option chosen by ≥ τ_o of the 8 samples; τ_o = 0.750 tuned on cal; single-correct MCQ as in the vote-share row): cal 338, test 35 (-3 [-27, +22] vs always answering SC-8). Multi-correct test marks: SC-8 vote -11, per-option -10.

Detector vs vote share as the abstention signal (same SC-8 answers, test): +11 marks [-2, +26].
