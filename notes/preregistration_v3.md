# Pre-registration: Select-or-Debate v3 on fresh questions

Written 2026-11-20, before any answer to the fresh questions was generated. Committed with the frozen policy so the commit time fixes the order.

## Why

- **Version 1** (pre-registered, `notes/preregistration.md`) beat both MAD-M² variants and tied plain debate (MAD).
- **Version 2** (exploratory) added the maths verifier and lenient MMLU-Pro labels.
  - **Maths:** it beat MAD by 2.9 points.
  - **MMLU-Pro:** it lost 4.7 points, because debate is worth about 4 points over voting there.
- **The problem with the evidence.** The old test split has now been looked at twice. So version 3 is tested once, on questions never used in this project.

## What is frozen

### Detector

- **Combiner:** the version 2 "free + verifier" combiner, `results/e6v3/combiner.pkl` (sha256 `dfa2fe61…0819`).
- **Training data:** the 567 tuning questions, with lenient MMLU-Pro labels.
- **Features:** token-confidence signals, agreement among the three first-round answers, and the Qwen2.5-Math-PRM-7B lowest and last step scores. The verifier scores are for maths only; MMLU-Pro marks them missing.

### Policy

The policy is `results/e6v3/policy.json` (sha256 `5d559fae…7b02`), with thresholds tuned per question type on real tuning-split outcomes at no more than MAD's cost.

- **Maths:**
  - **Select:** if the top score is at least 0.7, return that answer.
  - **Debate:** otherwise run MAD round 2 and take a score-weighted vote over both rounds.
- **MMLU-Pro:**
  - **Stop:** if all three answers agree and the top score is at least 0.5, return it.
  - **Resample:** otherwise, if the top score is below 0.1, draw three fresh answers and take a weighted vote over all six.
  - **Debate:** otherwise run MAD round 2 and take a weighted vote over both rounds.

## Fresh questions

- **Selection.** We drew 600 MATH and 400 MMLU-Pro questions at random (seed 2611) from the official test files. Every question used anywhere in this project was excluded first. The list is `results/fresh/questions.json` (sha256 `e4e85a74…e35ee8`); its overlap with the project's question set is 0.
- **Generation.** Same model (Qwen2.5-7B-Instruct AWQ), engine, prompts, sampling (temperature 1.0, top-p 1.0) and 4,096-token cap as the main runs. For each question:
  - eight first-round answers;
  - a MAD round 2 over answers 0–2, three samples;
  - verifier scores for answers 0–2 on MATH questions.
- **Missing records.** If any question still lacks a record after retries, it is dropped from every method, and the number dropped is reported.

## Analysis

MMLU-Pro answers are graded leniently (option text mapped to its letter) in the primary analysis; official strict grading is also reported.

**Primary:**
- **Comparison:** SoD3 minus MAD, accuracy on all 1,000 fresh questions.
- **Test:** paired bootstrap 95% CI and McNemar test, two-sided, α = 0.05.
- **Hypothesis:** SoD3 beats MAD.

**Secondary,** Holm-corrected over three:
1. SoD3 − MAD on MATH (expected positive);
2. SoD3 − MAD on MMLU-Pro (expected near zero);
3. SoD3 − SC-8 on all questions.

**Also reported:**
- tokens per question;
- the actions taken;
- the agreement gate;
- strict grading;
- the frozen policy on the old test split, labelled as a third look at that split.

No threshold, feature or rule changes after this commit. Any deviation will be reported as a deviation.

## Addendum (2026-11-20, after the old-split check, before any fresh output was read)

**The old-split check.** Run as planned, the frozen policy on the old test split (a third look at that split) gives:
- **All questions:** −0.7 [−1.6, +0.2] vs MAD.
- **Maths:** +0.8 [−0.1, +1.7] vs MAD, using 22% fewer tokens.
- **MMLU-Pro:** −3.5 [−5.5, −1.5]. Stopping when the three agents agree loses to debate there, and voting loses by 4.0.

**The primary analysis above is unchanged.** We add three comparisons, Holm-corrected over these three. They are hypotheses formed on the old split and tested on fresh data:

- **A1.** "SoD3 on maths, MAD on MMLU-Pro" minus MAD, on all fresh questions. Expected ≥ 0.
- **A2.** MAD − SC-8 on fresh MMLU-Pro. Expected > 0: debate is worth more than voting on MMLU-Pro.
- **A3.** MAD − SC-8 on fresh MATH. Expected ≤ 0: debate is not worth more than voting on maths.
