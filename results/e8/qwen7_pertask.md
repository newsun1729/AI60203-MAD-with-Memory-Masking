# Qwen-7B response surfaces per task (existing E3 grid; lenient multiple-choice grading; retrospective)

| Surface | grid rows | pull of 1 right (logit) | push of 1 wrong (logit) | right x wrong | none shown @p=.5 | 1 right @.5 | 1 wrong @.5 | 1 right + 2 wrong @.5 |
|---|---|---|---|---|---|---|---|---|
| pooled | 6000 | 2.32 | 0.23 | -0.71 | 0.50 | 0.91 | 0.44 | 0.61 |
| gsm8k | 3210 | 3.35 | 0.05 | -0.99 | 0.53 | 0.97 | 0.51 | 0.80 |
| math | 1014 | 1.71 | 0.44 | -0.44 | 0.49 | 0.84 | 0.38 | 0.48 |
| mmlu_pro | 1740 | 1.95 | 0.61 | -0.61 | 0.50 | 0.87 | 0.35 | 0.37 |

## MAD on the old test split: measured vs surface prediction, by first-round situation

Hard = at most 2 of the 8 first-round answers right; c = right answers among the 3 agents.

| Task | situation | questions | predicted per-agent | measured per-agent | predicted MAD | measured MAD | SC-8 |
|---|---|---|---|---|---|---|---|
| gsm8k | c=0, hard | 53 | 0.21 | 0.13 | 12% | 13% | 0% |
| gsm8k | c=0, not hard | 18 | 0.45 | 0.39 | 43% | 44% | 78% |
| gsm8k | c=1, hard | 25 | 0.66 | 0.57 | 72% | 56% | 24% |
| gsm8k | c=1, not hard | 119 | 0.80 | 0.85 | 89% | 86% | 91% |
| gsm8k | c=2, not hard | 284 | 0.99 | 0.97 | 100% | 98% | 99% |
| gsm8k | c=3, not hard | 547 | 1.00 | 1.00 | 100% | 100% | 100% |
| math | c=0, hard | 127 | 0.08 | 0.03 | 2% | 2% | 2% |
| math | c=0, not hard | 7 | 0.19 | 0.19 | 10% | 14% | 57% |
| math | c=1, hard | 32 | 0.34 | 0.33 | 27% | 34% | 19% |
| math | c=1, not hard | 30 | 0.49 | 0.48 | 48% | 50% | 90% |
| math | c=2, not hard | 69 | 0.92 | 0.88 | 98% | 88% | 99% |
| math | c=3, not hard | 130 | 1.00 | 1.00 | 100% | 100% | 100% |
| mmlu_pro | c=0, hard | 292 | 0.06 | 0.11 | 1% | 10% | 0% |
| mmlu_pro | c=0, not hard | 14 | 0.12 | 0.07 | 4% | 7% | 57% |
| mmlu_pro | c=1, hard | 69 | 0.27 | 0.44 | 17% | 46% | 3% |
| mmlu_pro | c=1, not hard | 72 | 0.37 | 0.46 | 31% | 46% | 68% |
| mmlu_pro | c=2, hard | 6 | 0.84 | 0.72 | 93% | 83% | 0% |
| mmlu_pro | c=2, not hard | 115 | 0.91 | 0.81 | 97% | 83% | 90% |
| mmlu_pro | c=3, not hard | 238 | 1.00 | 1.00 | 100% | 100% | 100% |

## Totals (old test split)

| Task | n | measured MAD | pooled-surface prediction | per-task prediction | SC-8 |
|---|---|---|---|---|---|
| gsm8k | 1048 | 91.3 | 88.5 | 92.7 | 91.3 |
| math | 397 | 55.7 | 60.2 | 56.8 | 60.2 |
| mmlu_pro | 806 | 53.7 | 55.2 | 48.9 | 49.8 |
