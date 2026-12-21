# Pre-registration: E9 (a corrected debate model on new questions) and E10 (step-level masking)

Written 2026-11-22, before any E9 first-round answer, any E9 debate or any E10 debate was generated. Both are the two "in reach" next steps of the report (Part 10). Everything below is fixed now; results are reported whatever they are.

## E9: a corrected model of debate, tested on new questions

**Why.** E8's frozen predictions missed measured debate accuracy by 4.4 points on average. The checks done after scoring (`results/e8/exploratory.md`, labelled post hoc) pointed to three causes:
1. The three round-2 agents mostly agree, so they do not vote independently.
2. The per-agent surface was too steep in real debates.
3. The official vote can be right when only one agent is right.

These were found on the E8 held-out data, so they need new data to test them.

**Predictor C** (`madmm/e9.py`, function `fit`). It is fitted only on E8 data: the fit-question grids, plus the E8 held-out debates of Qwen-7B, Llama-8B and Phi-4-mini.
- **Per-agent accuracy π = f_C(c, e, difficulty).** The E8 surface form is used, plain or with difficulty interactions, chosen by grouped 5-fold cross-validation as in E8. It is fitted on the grid rows plus the per-agent rows of the real E8 debates, with an indicator for real-debate rows. Predictions use the real-debate setting.
- **Agreement.** K, the number of right agents among three, is beta-binomial with mean π and intra-question correlation ρ. ρ is estimated by maximum likelihood per task, pooled over the three models:

  | Task | ρ |
  |---|---|
  | MATH | 0.32 |
  | MMLU-Pro | 0.38 |
  | CSQA | 0.56 |

- **The vote.** v_k = P(official vote right | k right agents), counted per task on the same E8 debates:

  | Task | k = 0 | k = 1 | k = 2 | k = 3 |
  |---|---|---|---|---|
  | MATH | 0 | 0.26 | 0.99 | 1 |
  | MMLU-Pro | 0 | 0.15 | 1 | 1 |
  | CSQA | 0 | 0.04 | 1 | 1 |

- **Prediction.** P(debate right) = Σ_k P(K = k) · v_k.
- **Frozen file.** `results/e9/predictor.json`.
- **In-sample check on E8**, the data C was fitted on, so not a test: C misses the nine E8 cells by 0.9 points on average, against 3.9 for B.

**Compared with:**
- **B.** The frozen E8 surface with a majority of three independent agents, exactly as pre-registered for E8.
- **B per agent.** The E8 post hoc fix: debate equals per-agent accuracy from B.
- **No change.** Debate equals the first-round vote of three.

**New test.**
- **Questions:** 200 per task, never used anywhere in this project: not in the core set, the fresh set or E8. The tasks are MATH, MMLU-Pro and CommonsenseQA (dev split). Seed 2711, `results/e9/items.json`.
- **Models:** Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct, both 4-bit AWQ. These are the two E8 models that fit on the lab GPU; Phi-4-mini needs 16-bit weights that do not fit there.
- **Per question:** eight first-round answers, then plain debate with agents 0–2.
- **Settings:** the same prompts, sampling (temperature 1.0) and 4,096-token output cap as everywhere else. Multiple choice is graded leniently, as in E8.
- **Order.** Predictions are written down and committed from the first-round answers alone, before any E9 debate is generated.

**Hypotheses:**
- **H1 (primary).** Over all E9 questions (6 cells × 200), C has a lower per-question Brier score for "debate is right" than B. We report Brier(B) − Brier(C) with a 95% bootstrap interval over questions within cells; H1 holds if the interval is above zero.
- **H2.** Over the six cells, C has a lower mean absolute error of predicted debate accuracy than B and than "no change". We report the differences with 95% intervals.
- **H3.** C has a lower mean absolute error than "B per agent". This tests whether modelling agreement and the vote adds anything beyond dropping the majority step.
- **H4 (descriptive).** We report:
  - the correlation and sign agreement between predicted and measured (debate − vote of 8) across the six cells;
  - a router that debates where C predicts debate > vote of 8 and votes otherwise, against always debating and always voting.

  With six cells this is weak and is reported as such.

**Run settings.**
- **Machine:** all on the lab PC (RTX 3050, 8 GB).
- **First round:** 6,144-token context for both models. The prompt is short, so the 4,096-token answer is never cut.
- **Debate, Qwen-7B:** 12,288-token context, as for the E8 Qwen debates.
- **Debate, Llama-8B:** 8,192 tokens, the limit of this GPU. The E8 Llama debates used 16,384 on Kaggle. The engine shortens the answer budget when the prompt plus the answer would exceed the limit, and skips the prompt if the prompt alone does. We will report how many debates are affected.
- **Missing records:** a question without a debate record is dropped from its cell and counted.

## E10: step-level masking with a maths verifier

**Why.** MAD-M² hides whole answers. Our Part 5 analysis says a mask needs a detector far better than the paper's, and that a maths verifier is close to good enough. A whole wrong answer often starts with correct steps, though. E10 tests whether keeping those steps helps.

**Setup** (`madmm/e10.py`).
- **Model and questions:** Qwen2.5-7B, the maths questions of the old test split (GSM8K, MATH, AIME). This is 1,493 questions; one is excluded because the verifier had cut the middle of an over-long answer, so its steps and scores do not line up.
- **Round-1 agents:** pool answers 0–2, the same answers the earlier MAD, M²(O) and M²(S) runs used.
- **Verifier scores:** each answer was already scored step by step by Qwen2.5-Math-PRM-7B (`results/e5/prm.jsonl`). Steps are the reasoning split on blank lines, plus a final-answer step.
- **Threshold:** fixed now at 0.5. A step is "bad" when the verifier gives it P(correct) < 0.5. Nothing is tuned.

**Two new masks.**
- **V (answer level).** Hide an answer if any of its steps is bad. This is the paper's kind of masking with a better detector.
- **S (step level).** Keep each answer up to its first bad step. Hide the rest, including the final answer, and add a note saying the rest was removed. An answer whose first step is bad is hidden; an answer with no bad step is shown whole.

**How contexts are handled.**
- **Every answer hidden:** the agent gets the plain chain-of-thought prompt, the repository's behaviour.
- **Mask changes nothing:** where no answer has a bad step, V's and S's contexts are identical to MAD's, so MAD's existing record is used.
- **Mask changes something:** the 823 questions where a mask changes the context are generated new, 1,646 requests of three agents each, on the lab PC with a 12,288-token context.

**Hypotheses.** All three are paired over the 1,493 questions, with a 95% bootstrap CI and an exact McNemar test, Holm-corrected over the three:
- **H1 (primary).** S beats plain debate.
- **H2.** S beats V: keeping the right steps adds to hiding the wrong answers.
- **H3.** V beats plain debate.

The paper's M²(O) and M²(S) and the vote of 8 are shown for reference only.

## Frozen files

These are committed before any E9 first-round answer or any E9 or E10 debate. SHA-256, first 16 hex digits; the job files are not in git (they can be rebuilt with the commands above).

| File | SHA-256 |
|---|---|
| `results/e9/predictor.json` | `e32c8b2a55b176ba` |
| `results/e9/items.json` | `d82e71e85571d468` |
| `results/e9/jobs/pool.jsonl` | `c53dfcf8420b5482` |
| `results/e10/contexts.json` | `d5d299866cda172e` |
| `results/e10/jobs.jsonl` | `23363b8ab5412295` |
| `madmm/e9.py` | `bf35c4e046b35953` |
| `madmm/e10.py` | `ecbe59731f69d132` |
| `madmm/e8.py` | `305ca0f43acffb72` |
| `madmm/core.py` | `08bf375ca1414642` |
| `madmm/prm.py` | `6557825001797d80` |
| `results/e5/prm.jsonl` | `15953875a480e30f` |

E9's per-question predictions (`results/e9/predictions.json`) will be added to this note with their hash once the first-round answers exist, before any E9 debate is run.

## Addendum: E9 predictions (added 2026-11-23, after the first rounds and before any E9 debate)

The first-round answers of both models are in (600 questions each, all with eight answers; 2 Qwen and 187 Llama answers reached the 4,096-token cap). The predictions below were computed from them with the frozen predictor and committed before any E9 debate was generated.

| File | SHA-256 |
|---|---|
| `results/e9/predictions.json` | `fbdc74c02027eeb9` |
| `results/e9/out/qwen7/pool.jsonl` (not in git) | `734fbe080267724e` |
| `results/e9/out/llama8/pool.jsonl` (not in git) | `d581e62b108f10a3` |

| Cell | Vote of 3 (no change) | Vote of 8 | Predicted debate, C | Predicted debate, B | B per agent |
|---|---|---|---|---|---|
| Qwen-7B, MATH | 56.5 | 62.0 | 60.2 | 57.9 | 57.8 |
| Qwen-7B, MMLU-Pro | 48.0 | 51.0 | 49.8 | 49.8 | 51.4 |
| Qwen-7B, CSQA | 75.0 | 77.5 | 75.5 | 80.2 | 80.0 |
| Llama-8B, MATH | 25.5 | 38.5 | 35.1 | 28.0 | 29.7 |
| Llama-8B, MMLU-Pro | 33.0 | 37.5 | 36.0 | 31.0 | 32.8 |
| Llama-8B, CSQA | 69.5 | 72.5 | 68.5 | 70.8 | 70.8 |

C predicts debate below the vote of 8 in all six cells, so the H4 router reduces to "always vote" here.
