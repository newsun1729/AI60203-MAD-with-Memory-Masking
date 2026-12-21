## A. Paper protocol (seeds 41-45, 100 questions each; AIME all 30) — accuracy %, mean ± std over seeds

| Method | aime24 | aime25 | mmlu_pro | math | gsm8k |
|---|---|---|---|---|---|
| CoT | – (paper 3.3) | – (paper 3.3) | – (paper 36.0 ± 6.3) | – (paper 49.2 ± 3.8) | – (paper 64.8 ± 5.4) |
| CoT-SC | – (paper 10.0) | – (paper 10.0) | – (paper 39.2 ± 4.0) | – (paper 58.0 ± 1.0) | – (paper 83.6 ± 3.9) |
| Vote-R1(3) | – (paper –) | – (paper –) | – (paper –) | – (paper –) | – (paper –) |
| Select-lowPPL(3) | – (paper –) | – (paper –) | – (paper –) | – (paper –) | – (paper –) |
| CW-vote(6) | – (paper –) | – (paper –) | – (paper –) | – (paper –) | – (paper –) |

## B. Full core set — accuracy % [95% bootstrap CI], mean input+output tokens per question

| Method | aime24 | aime25 | mmlu_pro | math | gsm8k | pooled | tokens/q |
|---|---|---|---|---|---|---|---|
| CoT | – | – | – | – | 62.5 [25.0, 87.5] (n=8) | 62.5 [25.0, 87.5] (n=8) | 306 |
| CoT-SC | – | – | – | – | 87.5 [62.5, 100.0] (n=8) | 87.5 [62.5, 100.0] (n=8) | 2027 |
| Vote-R1(3) | – | – | – | – | 75.0 [37.5, 100.0] (n=8) | 75.0 [37.5, 100.0] (n=8) | 978 |
| Select-lowPPL(3) | – | – | – | – | 62.5 [25.0, 87.5] (n=8) | 62.5 [25.0, 87.5] (n=8) | 978 |
| CW-vote(6) | – | – | – | – | 87.5 [62.5, 100.0] (n=8) | 87.5 [62.5, 100.0] (n=8) | 2027 |
| SC-8 | – | – | – | – | 87.5 [62.5, 100.0] (n=8) | 87.5 [62.5, 100.0] (n=8) | 2709 |

## C. Paired differences on questions where both methods ran (pooled)

| A vs B | diff (pp) [95% CI] | A-only right | B-only right | McNemar p | Holm p |
|---|---|---|---|---|---|
| CW-vote(6) vs CoT-SC | +0.0 [+0.0, +0.0] | 0 | 0 | 1 | nan |

## D. Parse failures and truncations (answers)

| Dataset | R1 answers | R1 parse fail | R1 truncated | MAD parse fail / trunc | MAD-M2(S) parse fail / trunc | MAD-M2(O) parse fail / trunc |
|---|---|---|---|---|---|---|
| aime24 | 0 | 0 (0.0%) | 0 | – | – | – |
| aime25 | 0 | 0 (0.0%) | 0 | – | – | – |
| mmlu_pro | 0 | 0 (0.0%) | 0 | – | – | – |
| math | 0 | 0 (0.0%) | 0 | – | – | – |
| gsm8k | 64 | 0 (0.0%) | 0 | – | – | – |

## E. Flips between rounds (question level, majority of 3; answer level, # correct of 3)

| Method | Q right→wrong | Q wrong→right | answers lost | answers gained |
|---|---|---|---|---|

## F. First-round composition (# correct of 3 agents)

| Dataset | 0/3 | 1/3 | 2/3 | 3/3 |
|---|---|---|---|---|
| aime24 | 0 | 0 | 0 | 0 |
| aime25 | 0 | 0 | 0 | 0 |
| mmlu_pro | 0 | 0 | 0 | 0 |
| math | 0 | 0 | 0 | 0 |
| gsm8k | 0 | 2 | 4 | 2 |