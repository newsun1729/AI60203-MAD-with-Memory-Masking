# Pre-registration (committed 2026-11-16, before any test-split generation)

## Split
`madmm.core.split_of(key)`: SHA-256 of `"madmm-split-v1|<dataset>:<id>"`, first 8 hex digits mod 10000 < 2000 → `cal`, else `test`.
Core set (`madmm.core.core_set()`): GSM8K 1319 (all), MATH 488 (union of paper seeds 41–45), MMLU-Pro 1000 (union of seeds topped up with RandomState(2026)), AIME24 30, AIME25 30 → 2867 questions.
Counts: cal 567 / test 2300.
The combiner, every threshold and every policy choice are fitted on `cal` only. `test` numbers for the new method are computed once.

## Predictions (from Plan.md)
- Q1: MAD-M² does not beat 6-sample voting on the pooled core set; its edge over plain MAD lies inside the 95% interval on most benchmarks.
- Q2: Correct memories raise accuracy and wrong ones lower it, both depending on difficulty; the paper's wrong-count-only model e^{-αe} fits held-out cells worse than the logistic surface.
- Q3: Oracle masking helps only on split first rounds; its gain is capped by their share.
- Q4: Verbal self-evaluation and perplexity discriminate weakly within a question (within-question AUC < 0.65); a combiner with verifier + program check does clearly better.
- Q5: Above a precision threshold, returning the detector's top answer matches masked debate at about half the tokens.
- Q6: Plain debate drops sharply under an injected persuasive wrong answer; receiver re-scoring cuts the damage; sender confidence does not.

## Primary comparisons (Holm-corrected, paired bootstrap + exact McNemar)
1. M² (S and O) vs MAD  2. M² vs CoT-SC(6)  3. Select-or-Debate vs confidence-weighted vote  4. Select-or-Debate vs M².

## Deviations from the paper fixed in advance
- Qwen2.5-7B-Instruct-AWQ (4-bit) on T4 in fp16, not bf16 full precision on RTX 3090 (a small full-precision check is planned).
- Max new tokens 4096 (paper: 24064 context). Truncations are counted and reported.
- Round-1 answers come from a shared 8-sample pool: MAD/M² use samples 0–2, CoT uses sample 0, CoT-SC uses 0–5.
- Objective masking reproduces the repo exactly: score = exp(mean log-prob of the rank-1 token), keep answers strictly above the median.
