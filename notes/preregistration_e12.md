# Pre-registration: E12, Select-or-Debate's MMLU-Pro rule retuned on more questions

Written 2026-11-23, before any E12 answer was generated. This is the last "within our resources" next step of the report (Part 10). Everything below is fixed now, and the results will be reported whatever they are.

## Why

Version 3 of Select-or-Debate (Part 6) tuned its MMLU-Pro thresholds on only 194 questions. In the pre-registered fresh test, it lost 1.5 points to plain debate (MAD) on 400 MMLU-Pro questions ([−4.0, +1.0]), giving back most of its maths gain. The question here is whether the MMLU-Pro rule holds up when it is tuned on more questions: does it match debate at lower cost?

## What stays the same as version 3

- **Model:** Qwen2.5-7B-Instruct AWQ, with the same prompts, sampling (temperature 1.0) and 4,096-token cap.
- **Combiner:** the frozen version 2 "free + verifier" combiner, `results/e6v3/combiner.pkl`. It is not retrained, and on MMLU-Pro it uses only token-confidence signals and agreement.
- **Actions:**
  - stop when the three answers agree and the top score is at least t_stop;
  - select when the top score is at least t_sel;
  - resample three fresh answers when the top score is below t_res;
  - otherwise debate with all three answers.

  The final answer is a score-weighted vote over both rounds.
- **Grid:** the same values for t_stop, t_sel and t_res (`madmm/e6_v3.py`, `GRID3`).
- **Rule:** the best accuracy at no more than MAD's tokens per question, with ties going to the cheaper policy.
- **Grading:** lenient MMLU-Pro grading, with strict grading also reported.

## What changes

- **Tuning set.** Version 3's 194 MMLU-Pro tuning questions, plus 1,000 new MMLU-Pro questions.
  - New questions need eight first-round answers and a MAD round 2 over answers 0–2.
  - A new question missing a record is left out of tuning, and the number left out is reported.
- **Order.**
  1. The tuning set is generated first.
  2. The policy is tuned (`python -m madmm.e12 tune`), written to `results/e12/policy.json`, and committed.
  3. Only after that commit is any test-set answer generated.
- **Pipeline check, done before this note.** With no new questions, the pipeline returns version 3's frozen MMLU-Pro thresholds (t_stop 0.5, no select, t_res 0.1). Applied to version 3's 400 fresh MMLU-Pro questions, it reproduces version 3's published result of −1.5 points against MAD.

## Questions

- **Draw.** 1,400 MMLU-Pro questions were drawn at random (seed 2811) from the official test file. Everything used anywhere in this project was excluded first: the core set, the fresh questions, E8 and E9.
- **Split.** The first 1,000 are the tuning set and the other 400 are new test questions. The list is `results/e12/items.json`.
- **Test set.** The test set is those 400 new questions plus the 400 fresh MMLU-Pro questions of version 3's test, 800 in all. Neither half is used in tuning. The second half was used once, to test version 3's frozen policy; the new policy is tuned without it.

## Hypotheses

All comparisons are on the 800 test questions, using a paired bootstrap 95% CI and an exact McNemar test.

- **H1 (primary, non-inferiority).** The retuned policy is no more than 2 points worse than MAD: the lower end of the 95% CI of (retuned − MAD) is above −2 points. Tokens per question are reported next to it.
- **H2.** The retuned policy beats version 3's MMLU-Pro policy.
- **H3.** The retuned policy beats the vote of 8 (SC-8).

H2 and H3 are Holm-corrected over the two. The agreement gate and strict grading are also reported.

## Run settings

- **Machine:** all generation on the lab PC (RTX 3050, 8 GB).
- **Context:** 6,144 tokens for first rounds and 12,288 for debates, as in E9 and E10.

## Frozen files

These are committed before any E12 answer is generated. SHA-256, first 16 hex digits; job files are not in git and can be rebuilt with `python -m madmm.e12 select`.

| File | SHA-256 |
|---|---|
| `madmm/e12.py` | `0f469a76999a1382` |
| `madmm/e6_v3.py` | `f97474811a65d6c6` |
| `results/e12/items.json` | `bdfcdceeb051a6d5` |
| `results/e12/jobs/tune_pool.jsonl` | `f2d900a3ccebbb75` |
| `results/e12/jobs/test_pool.jsonl` | `fe4d69c908d3db63` |
| `results/e6v3/combiner.pkl` | `dfa2fe61c5b56e2d` |
| `results/e6v3/policy.json` | `5d559faeb5f0a660` |
