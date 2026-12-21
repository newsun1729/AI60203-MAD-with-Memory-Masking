# Pre-registration: E8, predicting when debate pays, across models and tasks

Written 2026-11-20. The design and analysis plan below were fixed before any held-out debate was generated. The predictions themselves are in `results/e8/predictions.md` and `predictions.json`; their hashes are listed at the end. Both files are committed together with this note.

## Question

Can a response surface tell us, for a given model and task, how a debate will turn out? The surface is measured from controlled contexts, in which an agent is shown c right and e wrong answers. It must predict three things it was not fitted on:
1. plain debate (MAD);
2. the paper's objective masking, M²(O);
3. a mixed-model debate.

It should also tell us when debate beats a vote.

**Related work.**
- **Debate vs voting.** Kaesberg et al. (2025) report that voting suits reasoning tasks and consensus suits knowledge tasks. Choi et al. (2025) argue that debate alone has no upward drift. Hu et al. (2025) give conditions under which debate beats the first-round vote.
- **Generation vs verification.** Song et al. (2025) show that the gap between generating and verifying an answer differs by task.
- **Mixing models.** Zhang et al. (2025a) report that heterogeneous agents help.
- **Our own retrospective finding** (`results/e8/qwen7_pertask.md`): on hard MMLU-Pro questions, Qwen-7B debate recovers far more than a surface fitted on the original E3 grid predicts. With one right answer among three it reaches 46% against a predicted 17%. MATH does not show this. Our interpretation is that on multiple choice an agent can recognise a right answer it could not produce. The original grid never showed hard questions one right answer next to two wrong ones.

## Design

**Models:**
- Qwen2.5-7B-Instruct (AWQ);
- Llama-3.1-8B-Instruct (AWQ);
- Phi-4-mini-instruct (fp16);
- Qwen2.5-32B-Instruct (AWQ).

**Tasks:** MATH, MMLU-Pro, and CommonsenseQA (dev split; Talmor et al., 2019).

**Questions per task:** 150 fit questions and 200 held-out questions, none used elsewhere in the project. The exception is that MATH and MMLU-Pro held-out questions come from the fresh set of the version 3 test. Fit and held-out sets do not overlap.

**Sampling and grading:** the same prompts, sampling (temperature 1.0, top-p 1.0) and 4,096-token cap as the rest of the project. Multiple-choice answers are graded leniently: option text is mapped to its letter.

**Grid.** On each fit question an agent is shown every (c, e) combination with c + e = 1–3 that the question's eight answers allow, two samples each. Questions where all eight answers are right are skipped.

**Two surfaces per cell, both fitted only on fit-question grid rows:**
- **A, E3 design.** Only the cells the original E3 grid used: all 9 cells on contested questions (at least 3 right and 3 wrong), and (1,0), (0,1), (1,1) on other questions. The model is plain logistic in logit(difficulty), c, e and c×e.
- **B, full design.** All grid rows. The model is the same plain form or one with difficulty interactions (c×logit p, e×logit p), whichever has the lower grouped 5-fold cross-validated log loss on the fit rows.

**Predictions** for each held-out question come from its eight first-round answers only:
- **Debate:** MAD accuracy = P(at least 2 of 3 round-2 agents right), from f(c, e, p) with c, e taken from agents 0–2.
- **Masking:** M²(O) uses the masked context.
- **Mixed-model debate:** one first-round answer each from Qwen-7B, Llama-8B and Phi-4-mini, shown in a random order. Each model answers once using its own B surface; the prediction is the majority of the three.

**Baselines, measured from the held-out first-round answers:**
- CoT (one answer);
- the vote of the three first-round answers;
- SC-6, equal to MAD in number of generations;
- SC-8.

**Blind cells:** all except Qwen-7B on MATH and on MMLU-Pro, whose MAD results on these questions were already known from the version 3 test. That leaves 10 blind cells.

## Hypotheses and tests

- **H1 (primary).** Over the 10 blind cells, surface B has a lower mean absolute error in predicted MAD accuracy than each of:
  - surface A;
  - the pooled Qwen-7B surface from E3 (transfer);
  - the no-change predictor (MAD = first-round vote of three).

  We report the MAE differences with 95% intervals from a bootstrap over questions within cells.
- **H2 (recognition).** For each model, the residual (measured − predicted, surface A) on both multiple-choice tasks is larger than on MATH. Expected in at least 3 of the 4 models.
- **H3.** Surface B shrinks the multiple-choice residuals relative to surface A: lower mean absolute residual on multiple-choice cells.
- **H4 (masking).** Over the blind cells, the predicted sign of M²(O) − MAD matches the measured sign in a majority of cells. We also report the MAE of predicted M²(O) accuracy.
- **H5 (mixed models).** For each task we report the predicted vs measured mixed-model accuracy, and mixed − best single-model MAD with a paired 95% CI. Following Zhang et al. (2025a) we expect mixed ≥ best single model, with no direction committed in advance.
- **H6 (debate vs vote).** Over the blind cells we report:
  - the Pearson correlation between predicted and measured (MAD − SC-8);
  - the sign agreement between them;
  - the accuracy of a router that debates where B predicts MAD > SC-8 and votes otherwise, against always debating and always voting.

**Reporting.** Everything is reported whatever the outcome. If a question lacks a debate record after retries, it is dropped from that cell and the count is reported. No surface, threshold or rule changes after the predictions are committed.

## Run settings (fixed with the predictions)

- **Context limits.** The engine shortens the output budget when prompt plus output would exceed the context limit, and skips the prompt if it alone exceeds it.
  - **Fit grids.** Qwen-7B and Qwen-32B: 12,288 tokens. Llama-8B: 8,192. Phi-4-mini: 16,384. Llama is limited by the lab PC's 8 GB GPU. Its grid contexts longer than that are skipped, and the count is reported. These are mostly contexts holding one or more runaway answers.
  - **Held-out runs.** Debate and M²(O) for Llama and Phi-4, and all three models' mixed-model debates: 16,384 tokens, on Kaggle. Qwen-32B: 12,288. Qwen-7B debate and M²(O): 12,288 on the lab PC, the same as its grid.
- **Llama grid split.** The Llama grid ran on the lab PC (forwards through the job list) and on Kaggle (backwards from the end), with identical settings. Where both produced a request, the lab record is kept.
- **Evaluation code fixes before freezing.** Missing M²(O) records are dropped rather than counted wrong. The mixed-model comparison uses only questions that have every model's records.

## Frozen files

Committed together in one commit, before any held-out debate, masked debate or mixed-model debate was generated. SHA-256 (first 16 hex digits):

| File | SHA-256 |
|---|---|
| `results/e8/predictions.json` | `174a5c738165185c` |
| `results/e8/predictions.md` | `e7f3fd4cd0906510` |
| `madmm/e8.py` (surfaces, predictions, evaluation) | `6afa6ddaf484df95` |
| `madmm/core.py` | `08bf375ca1414642` |
| `results/e8/items.json` (fit and held-out questions) | `eea3924e4237de99` |
| `data/csqa/csqa_test.jsonl` | `72de551e234ae1e0` |
| `results/e8/jobs/qwen7_round2.jsonl` | `f78bdfd4ecd1f8cb` |
| `results/e8/jobs/llama8_round2.jsonl` | `8630c437f8c3940e` |
| `results/e8/jobs/phi4_round2.jsonl` | `70efb3b617dcbaf1` |
| `results/e8/jobs/qwen32_round2.jsonl` | `a128cf0cae96f1bc` |
| `results/e8/jobs/het.jsonl` (mixed-model debate) | `79ee6d00716a1297` |

The Kaggle copies of the held-out job files (`kaggle/code_ds/jobs/`) are byte-identical to these.

**Fit-grid completeness.** Every grid request has a record for all four models. The Llama grid has 2,330 records: 576 requests were done on both machines and the lab copy was kept. 28 Llama grid contexts were longer than the 8,192-token limit and were skipped, so they have no rows.

## Deviations (added 2026-11-22, after the freeze, before any held-out result was scored)

1. **Qwen-32B held-out runs not yet done.** The first Kaggle session for them failed at its startup check, because the check loaded the 32B model on one GPU. The weekly Kaggle GPU quota then ran out. The three Qwen-32B cells are reported as "not run" and left out of H1–H6, so H1 covers 7 blind cells instead of 10. They will be run, and scored with the same frozen predictions, when the quota resets.
2. **Qwen-7B mixed-model answers split across machines.** Kaggle produced 384 of the 600 before its time budget ran out. The other 216 were run on the lab PC with the same model, prompts, sampling and 16,384-token context.
3. **The evaluation code** now skips a cell that has no held-out records, rather than failing on it.
