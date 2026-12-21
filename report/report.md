# Does hiding wrong answers make multi-agent debate better?

**Reproducing and testing MAD-M² (ICLR 2026), and a cheaper alternative**

**Team:** Naveensurya V (26AI60R10) · Sachet Vijay (26AI60R16) · Swarnotaj Kundu (26AI60R09)

FML course project, December 2026

---

## Summary

MAD-M² ("Multi-Agent Debate with Memory Masking", Tian et al., 2026) changes multi-agent debate (Du et al., 2024) in one way: before the second round, it hides first-round answers it thinks are wrong. We first reproduced the paper. When its gain did not hold up, we asked six follow-up questions, each raised by the answer to the one before. Part 3 lists them and marks, for each, what earlier work had already shown and what is ours.

**Reproducing the paper (Part 2).**
- **Paper's protocol.** Five samples of 100 questions per benchmark. Our debate numbers match the paper's Table 1 to within about one standard deviation.
- **Full sets.** On all 2,867 questions, neither masking variant beats plain debate: −0.5 points [−1.2, +0.3] for M²(S) and −0.9 [−2.1, +0.2] for M²(O). The same holds on Llama-3.1-8B.

**The six questions that followed:**

1. **Is the paper's assumption right? (ours; Part 4)** No. One correct answer takes accuracy on hard questions from 51% to 98%, and wrong answers mostly dilute correct ones. The paper's e^(−αe) fits worse than a simple logistic model (held-out log loss 0.574 vs 0.431).
2. **How good would a mask have to be? (ours; Part 5)** To gain 2 points, it must hide wrong answers about 25 percentage points more often than right ones. The paper's signals are worth 1.5 to 2.1 points at best; agreement, program checks and a maths verifier would be worth 4.7 to 5. A pre-registered test confirms it: masking with the maths verifier beats plain debate on 1,493 maths questions by 2.1 points, and by 2.5 when the right steps of a partly wrong answer are kept (Holm p < 0.01). That is a win over debate, not over voting: on maths a plain vote of 8 is already ahead of debate, and the best mask beats it by only 1.3 points [0.0, +2.7] (p = 0.07) at 1.8 times its tokens. The test covers one model, maths only, and questions earlier parts had used.
3. **Is a good detector better used to skip the debate? (similar work exists; Part 6)** Deciding per question whether to debate is not new (Eo et al., 2025; Fan et al., 2026); our policy, Select-or-Debate, and its tests are.
   - It beats both MAD-M² variants by about 2 points (Holm p < 0.01) and ties plain debate (+1.0, p = 0.08); its cheap version matches debate with 40% fewer tokens.
   - At equal cost it beats a DOWN-style gate by 2.7 points and early-stopping self-consistency by 1.5.
   - In a pre-registered test on 1,000 fresh questions, the single policy does not beat debate (+0.7, p = 0.4). Its maths half does (+2.2, Holm p = 0.03). Its MMLU-Pro half does not recover with more tuning data (−3.8 on 800 more questions, pre-registered): on MMLU-Pro, always debate.
4. **Does it survive harder conditions? (ours, in settings from earlier work; Part 7)** One persuasive wrong answer costs debate 18 points, and the paper's mask keeps it about as often as chance. On Llama, masking again fails.
5. **Is debate worth it at all? (already known; Part 8)** It depends on the task and the model, as Kaesberg et al. (2025) and Choi et al. (2025) found. For Qwen-7B, debate beats a vote of 8 on MMLU-Pro (+6.3) and loses on MATH (−4.1), confirmed on fresh questions; for Llama-8B it never wins.
6. **Can we predict a debate before running it? (ours; Part 9)** We wrote down predictions for four models and three tasks, then ran the debates. Over the 10 cells whose results we did not know in advance, the predictions miss by 3.6 points on average, against 5.4 for assuming debate changes nothing. Two simpler versions of the model do about as well (3.8 and 3.9), so the extra detail of ours is not shown to help. The predictions also cannot yet tell when debate beats a vote of 8: a router that follows them does no better than always voting. Masking failed in all 12 cells. The main reason for the misses: after round 2 the three agents tend to agree, instead of answering independently. A corrected model, tested on 1,174 more new questions, misses by 2.2 points. From the measured surface we also derive when debate should beat a vote of 8: only on hard questions where wrong answers bunch on one option (multiple choice), not on free-form maths, where wrong answers scatter. It matches new data at r = 0.57.

**What it took (Part 10).** Two 16 GB T4 GPUs in time-limited sessions (about 56 hours) and one 8 GB RTX 3050 (about 52 hours): about 240,000 generated answers. Part 10 also says what stronger results would need.

---

## Part 1. The paper

**How MAD works** (Du et al., 2024). Three agents answer a question. In round 2, each agent reads all three answers and answers again. The final answer is the majority vote.

**What MAD-M² adds** (Tian et al., 2026). Before round 2 it removes some of the first-round answers. There are two versions:

- **M²(O), objective.** Each answer is scored by the model's own token confidence, and answers above the median are kept. In the official code the score is exp(mean log-probability of the top-ranked token). With three answers, this keeps only the most confident one.
- **M²(S), subjective.** The model is asked whether each answer is correct. YES and NOT SURE are kept. Each check is a full extra reasoning pass.

**The theory.** The paper's Assumption 2.1 says that an agent shown *e* wrong answers is right with probability e^(−αe). If that is true, fewer wrong answers always means higher accuracy.

**The evidence.** Table 1 reports results on five 100-question samples per benchmark. M²(S) is ahead of MAD by 0.6 points on MMLU-Pro and 1.2 on MATH, level on AIME 24, and behind on AIME 25 and GSM8K. The spread between samples is 1 to 6 points.

Before building on the paper, we asked two questions:

1. Does it reproduce with the same prompts, grader and question samples?
2. Does it hold on the full benchmark sets, with confidence intervals and baselines at the same cost?

Part 2 answers both. The questions that followed, and who asked them before us, are in Part 3.

---

## Part 2. Reproducing the paper

### Setup

| Item | Detail |
|---|---|
| Main model | Qwen2.5-7B-Instruct (Yang et al., 2024), 4-bit AWQ (Lin et al., 2024) |
| Second model | Llama-3.1-8B-Instruct (Grattafiori et al., 2024), 4-bit AWQ (499 test questions) |
| Part 9 models | Qwen2.5-7B, Llama-3.1-8B, Phi-4-mini-instruct (Abouelenin et al., 2025, fp16) and Qwen2.5-32B-Instruct (4-bit AWQ) |
| Verifier | Qwen2.5-Math-PRM-7B (Zhang et al., 2025b), maths only |
| Sampling | temperature 1.0, top-p 1.0, up to 4,096 output tokens |
| Questions | GSM8K 1,319 · MATH 488 · MMLU-Pro 1,000 · AIME 24/25 60 · JEEBench 515 (sources in Part 3). Part 6 adds 1,000 fresh MATH and MMLU-Pro questions; Part 9 adds 350 per task from MATH, MMLU-Pro and CommonsenseQA (dev split; Talmor et al., 2019) |
| Split | 567 questions for tuning, 2,300 for testing (hash split, fixed in advance) |
| Code | the official repository's prompts, answer parser and grader, unchanged; generation with vLLM (Kwon et al., 2023) |
| Compute | Two NVIDIA T4 GPUs (16 GB each) in 12 notebook sessions, about 56 hours; one RTX 3050 (8 GB), about 52 hours. Part 10 has the details |

We wrote down the hypotheses and the main comparisons before any test-split run (`notes/preregistration.md`).

### One shared pool of answers

We generated eight answers per question once. Round 1 of every debate method uses answers 0 to 2 from that pool, and every round-2 context is built from these saved answers. So all methods start from exactly the same first round and differ only in what they keep, which makes paired comparisons exact.

![F1](figures/F1_pipeline.png)

### Results under the paper's protocol

Accuracy in %, mean ± standard deviation over the paper's five 100-question seeds. Paper values in brackets.

| Method | MMLU-Pro | MATH | GSM8K |
|---|---|---|---|
| MAD | 42.6 ± 3.6 (43.0 ± 2.2) | 54.4 ± 4.0 (55.6 ± 3.7) | 91.2 ± 2.9 (91.8 ± 2.4) |
| M²(S) | 43.0 ± 4.3 (43.6 ± 2.3) | 54.2 ± 2.9 (56.8 ± 2.1) | 90.8 ± 2.9 (89.0 ± 4.0) |
| M²(O) | 42.0 ± 3.0 (42.4 ± 5.3) | 54.6 ± 3.1 (54.2 ± 2.6) | 90.8 ± 1.2 (89.0 ± 2.0) |
| CoT (single agent) | 33.4 ± 5.4 (36.0 ± 6.3) | 48.6 ± 4.3 (49.2 ± 3.8) | 76.4 ± 3.6 (64.8 ± 5.4) |
| CoT-SC (vote of 6) | 35.8 ± 3.1 (39.2 ± 4.0) | 57.8 ± 3.8 (58.0 ± 1.0) | 91.4 ± 2.1 (83.6 ± 3.9) |

**The debate rows match.** All are within about one standard deviation.

**The single-agent GSM8K rows do not.** Ours are 8 to 12 points higher, about two standard deviations. We ruled out three causes:
- **The parser and grader.** They are the repository's own and score 100% on the gold answers.
- **Quantization.** It does not explain the gap; see the quantization check below.
- **The token cap.** It does not explain it either.

We could not recover the paper's single-agent settings from the code. AIME has 30 questions per year, too few to compare.

### Checking it at full scale: all 2,867 questions

The table gives accuracy [95% bootstrap CI] (Efron and Tibshirani, 1993) and measured tokens per question, input plus output. SC-8 (a vote over 8 answers; Wang et al., 2023) and the confidence-weighted vote (Taubenfeld et al., 2025) are baselines the paper does not report.

| Method | Accuracy | Tokens per question |
|---|---|---|
| CoT (single answer) | 54.9 [53.2, 56.8] | 544 |
| CoT-SC (vote of 6) | 64.0 [62.2, 65.7] | 3,254 |
| Confidence-weighted vote of 6 | 64.0 [62.3, 65.8] | 3,254 |
| SC-8 (vote of 8) | 65.2 [63.5, 66.9] | 4,339 |
| **MAD** | **66.7 [64.9, 68.4]** | 6,706 |
| M²(S) | 66.2 [64.5, 68.0] | 8,053 |
| M²(O) | 65.7 [64.0, 67.5] | 4,604 |

Paired differences (McNemar, 1947, test; Holm, 1979, correction over the pre-registered set):

| Comparison | Difference, points [95% CI] | Holm p |
|---|---|---|
| M²(S) − MAD | −0.5 [−1.2, +0.3] | 0.25 |
| M²(O) − MAD | −0.9 [−2.1, +0.2] | 0.24 |
| M²(S) − CoT-SC | +2.2 [+1.1, +3.4] | 0.001 |
| M²(O) − CoT-SC | +1.7 [+0.5, +3.0] | 0.02 |

**Masking vs debate.** Masking does not beat plain debate.

**Debate vs voting.** Debate beats a vote of 6 by 2.7 points [+1.5, +3.8], but uses twice the tokens. A vote of 8 is 1.5 points behind debate at 65% of its tokens.

**Cost.** M²(S) is the most expensive method and not the most accurate.

![F4](figures/F4_acc_tokens.png)

### MMLU-Pro answers in the wrong format

15.6% of first-round MMLU-Pro answers fail the official parser. The repository never tells the model to answer with the option letter, so the model often writes the option text instead. For example, it answers "Lisa 2" when the option is G, and the grader marks this wrong.

We mapped option text back to its letter, using an exact match after normalisation, otherwise a unique containment match. This recovered 14.1% of answers; 1.6% stayed unmapped.

| Method | Official grading | Option text mapped to letter |
|---|---|---|
| CoT | 35.7 | 44.5 |
| SC-8 | 38.5 | 48.9 |
| MAD | 44.8 | 52.5 |
| M²(S) | 44.5 | 52.6 |
| M²(O) | 42.8 | 50.6 |

**Every method gains 8 to 10 points.** The ranking does not change.

**Debate's lead shrinks.** Its lead over SC-8 on MMLU-Pro drops from 6.3 to 3.6 points, because part of that lead was debate fixing the answer format.

### What round 2 changes

![F5](figures/F5_flips.png)

We counted questions where the majority answer changes between rounds:

| Method | Wrong → right | Right → wrong | Net fixed |
|---|---|---|---|
| MAD | 270 | 63 | +207 |
| M²(S) | 260 | 66 | +194 |
| M²(O) | 282 | 102 | +180 |

**M²(O) breaks the most answers.** Its median rule often keeps a single answer, and when that answer is wrong all three agents follow it.

### Quantization check

We compared full-precision Qwen2.5-7B-Instruct (fp16, two GPUs) with the 4-bit model on 100 GSM8K test questions × 8 answers, with identical sampling:
- **Single-sample accuracy:** 63.7% at full precision vs 69.2% for 4-bit (−5.5 points [−10.4, −0.5]).
- **Vote of 8:** 80.0% vs 83.0%, not significant.

Quantization does not lower our numbers.

### What the reproduction left us with

The paper's numbers reproduce under its own protocol, but its gain is not there on the full sets, and debate itself is only 1.5 points ahead of a vote of 8 answers that costs 35% fewer tokens. That raised the questions in Part 3.

---

## Part 3. What we asked next, and who asked it before

The reproduction raised one question, and each answer raised the next. The table lists them in that order. For each question it says whether earlier work had already answered it, whether similar work exists, or whether the question is ours. Each of Parts 4 to 9 starts with the same split.

- **Already known:** earlier papers reported this; we re-tested it on our runs.
- **Similar work exists:** earlier papers had the idea; the specific method and the tests are ours.
- **Ours:** we did not find earlier work asking this question; the measurements and the analysis are ours. The tools we used are still cited.

| # | Question | What raised it | Status | Earlier work | What is ours | Part |
|---|---|---|---|---|---|---|
| 0 | Does MAD-M² reproduce, and does it hold at full scale? | The paper's gains are smaller than the spread between its samples | Reproduction | MAD-M²: Tian et al. (2026). Debate: Du et al. (2024) | A full-scale, exactly paired re-test at equal cost; the shared answer pool; the MMLU-Pro answer-format problem | 2 |
| 1 | Is the paper's assumption about wrong answers right? | Masking did not help at full scale, so we checked the theory behind it | Ours | The assumption: Tian et al. (2026). Agents switching to wrong answers: Wynn et al. (2025) | Measuring how an agent reacts to *c* right and *e* wrong answers (the response surface); a logistic model that fits better | 4 |
| 2 | How good would a mask have to be? | One right answer nearly decides the outcome, so hiding one by mistake is costly | Ours | The signals: Fu et al. (2025), Kadavath et al. (2022), Tian et al. (2023), Gao et al. (2023), Chen et al. (2023), Lightman et al. (2024), Zhang et al. (2025b) | The perfect-mask ceiling, the break-even curve, a comparison of the signals as masks, and a pre-registered test of a maths-verifier mask, at answer and at step level | 5 |
| 3 | Is a good detector better used to skip the debate? | A detector good enough to mask with can often tell that no debate is needed | Similar work exists | DOWN (Eo et al., 2025), iMAD (Fan et al., 2026), early stopping (Li et al., 2024; Aggarwal et al., 2023), compute per question (Snell et al., 2024), weighted voting (Taubenfeld et al., 2025) | The Select-or-Debate policy; tests against DOWN-style gating and early stopping at equal cost; pre-registered tests on fresh questions | 6 |
| 4 | Does it survive harder conditions? | Clean benchmark results may not carry over | Ours, in settings from earlier work | Adversarial agents: Amayuelas et al. (2024). JEEBench and its skip rule: Arora et al. (2023). Llama 3: Grattafiori et al. (2024) | A planted-answer test of masking and a receiver-scored mask; detector-based skipping on JEE; moving the detector to Llama without labels | 7 |
| 5 | Is debate worth it at all, and on which tasks? | Select-or-Debate won on maths but lost on MMLU-Pro | Already known | Smit et al. (2024), Zhang et al. (2025a), Choi et al. (2025), Hu et al. (2025), Kaesberg et al. (2025), Wynn et al. (2025) | A pre-registered confirmation on fresh questions, and the same comparison on every dataset and model we ran | 8 |
| 6 | Can we predict a debate before running it? | If debate's value depends on the model and the task, a measured surface might say so in advance | Ours, building on earlier work | When debate beats voting: Choi et al. (2025), Hu et al. (2025), Kaesberg et al. (2025). Checking vs generating: Song et al. (2025). Mixed models: Zhang et al. (2025a) | Predictions from a measured surface, frozen before the debates were run, on four models and three tasks; the finding that round-2 agents end up agreeing; a corrected model tested on new questions; a condition for when debate beats a vote | 9 |

### Tools and data from earlier work

Everything outside the "What is ours" column comes from these sources.

| Taken from earlier work | Source |
|---|---|
| Multi-agent debate | Du et al. (2024) |
| Memory masking, M²(O), M²(S), Assumption 2.1, prompts, parser, grader, the 100-question protocol | Tian et al. (2026) and their official code |
| Chain-of-thought, self-consistency voting | Wei et al. (2022), Wang et al. (2023) |
| Confidence-weighted voting | Taubenfeld et al. (2025) |
| Detector signals: token confidence, P(True), verbal confidence, program checks, maths verifier | Fu et al. (2025), Kadavath et al. (2022), Tian et al. (2023), Gao et al. (2023), Chen et al. (2023), Zhang et al. (2025b) |
| Gating debate on confidence; stopping sampling early | Eo et al. (2025), Fan et al. (2026), Li et al. (2024) |
| JEE vote-share skip rule | Arora et al. (2023) |
| Debate vs voting; debate pays on knowledge tasks, voting on reasoning tasks | Smit et al. (2024), Zhang et al. (2025a), Choi et al. (2025), Hu et al. (2025), Kaesberg et al. (2025), Wynn et al. (2025) |
| Checking an answer can be easier than producing it (generation–verification gap) | Song et al. (2025) |
| Benchmarks | GSM8K (Cobbe et al., 2021), MATH (Hendrycks et al., 2021), MMLU-Pro (Wang et al., 2024), JEEBench (Arora et al., 2023), CommonsenseQA (Talmor et al., 2019), AIME 2024–25 |
| Models and tools | Qwen2.5 7B and 32B (Yang et al., 2024), Llama 3 (Grattafiori et al., 2024), Phi-4-mini (Abouelenin et al., 2025), Qwen2.5-Math-PRM (Zhang et al., 2025b), AWQ (Lin et al., 2024), vLLM (Kwon et al., 2023) |
| Statistics | bootstrap (Efron and Tibshirani, 1993), McNemar (1947), Holm (1979), AUROC (Hanley and McNeil, 1982), quantile mapping (Panofsky and Brier, 1968) |

---

## Part 4. Question 1: Is the paper's assumption right?

**Earlier work.** Assumption 2.1, that an agent shown *e* wrong answers is right with probability e^(−αe), is from Tian et al. (2026). Wynn et al. (2025) show that agents often switch from right to wrong answers during debate.

**Ours.** Measuring the reaction directly, with a controlled number of right and wrong answers shown, and the logistic model that fits it better.

### How agents react to right and wrong answers

Assumption 2.1 is a claim about how a second-round agent responds to the answers it is shown, so we measured that directly.

**Questions.** 200 hard questions, where 3 to 5 of the 8 pool answers are correct, plus 400 others with at least one right and one wrong answer.

**Setup.** We showed an agent exactly *c* correct and *e* wrong first-round answers taken from the pool. This used 3,000 requests with 2 samples each.

![F2](figures/F2_surface.png)

- **One correct answer is almost enough.** It takes accuracy from 51% to 98%.
- **Wrong answers on their own hurt.** They bring accuracy down to 37–39%, below solving from scratch (51%).
- **Agreeing wrong answers hurt more.** When the wrong answers agree with each other, accuracy is 42.5%, against 50.1% when they differ.
- **A wrong answer next to a correct one does little damage.** In a logistic model, the interaction term is −0.86 [−1.10, −0.63], while wrong answers on their own count for only 0.17 [0.01, 0.32]. Wrong answers hurt mostly by diluting the correct ones.
- **The paper's formula misses at both ends.** It predicts 100% when no wrong answers are shown (we measured 97.2%), and 46% for 1 right + 2 wrong (we measured 70%).

Held-out fit, 5 folds grouped by question:

| Model | Log loss | Brier score |
|---|---|---|
| Assumption 2.1, e^(−αe), α = 0.385 | 0.574 | 0.167 |
| Logistic in c, e and c × e, offset by the question's difficulty | 0.440 | 0.142 |
| Same, with a free slope on difficulty (used below) | **0.431** | **0.139** |

**Checking the fitted surface against real debates.** On the test split it predicts MAD at 66.6% (measured 67.4%), M²(O) at 66.1% (66.3%) and M²(S) at 68.1% (66.5%).

Its resolution is about ±2 points. That is good enough to compare detectors but not to settle 1-point differences, so every policy we picked with it was then run for real.

---

## Part 5. Question 2: How good would a mask have to be?

**Earlier work.** The candidate signals: MAD-M²'s own token confidence (Tian et al., 2026), group and tail confidence from DeepConf (Fu et al., 2025), the P(True) probe (Kadavath et al., 2022), verbal confidence (Tian et al., 2023), program checks (Gao et al., 2023; Chen et al., 2023), and process reward models (Lightman et al., 2024; Zhang et al., 2025b). AUROC follows Hanley and McNeil (1982).

**Ours.** The perfect-mask ceiling, the comparison of these signals as masks (within each question), the break-even curve, and the maths verifier as a masking signal, which the MAD-M² paper does not test.

### The ceiling: a perfect mask
An oracle mask keeps exactly the correct first-round answers. We ran it on the 976 questions where round 1 is mixed (1 or 2 of 3 agents right).

| Method | 1 of 3 right | 2 of 3 right | All mixed |
|---|---|---|---|
| M²(O) | 58.5 | 87.1 | 74.9 |
| M²(S) | 59.2 | 93.0 | 78.6 |
| SC-8 | 55.4 | 95.3 | 78.3 |
| MAD | 61.6 | 92.1 | 79.1 |
| Oracle mask | 96.4 | 99.3 | 98.1 |

**The ceiling.** Over all 2,867 questions, the oracle is worth +6.45 points over MAD. The real masks get none of it.

### Which signals can tell right from wrong
A mask needs to separate right and wrong answers *to the same question*, so we report within-question AUROC (Hanley and McNeil, 1982), computed within each question and averaged. This is the chance that a correct answer scores higher than a wrong answer to the same question; 0.5 is a coin flip. The scores are for first-round answers on the test split.

| Signal | Within-question AUROC |
|---|---|
| Ask "is it correct?" (M²(S)) | 0.639 |
| Token confidence (M²(O); Tian et al., 2026) | 0.640 |
| Mean token confidence (Fu et al., 2025) | 0.678 |
| P(True) probe (Kadavath et al., 2022) | 0.738 |
| Agreement with the other samples | 0.847 |
| Logistic combiner of all signals | 0.865 |
| Program check, maths only (Gao et al., 2023) | 0.898 |
| Maths verifier (Qwen2.5-Math-PRM-7B, lowest step score; Zhang et al., 2025b), maths only | **0.906** |

**The verifier is the best single-pass signal.** It reads one answer and needs no extra samples. Taking the lowest step score follows Lightman et al. (2024). We loaded the model's backbone and score head directly, because its own code fails on the current transformers library. It covers maths questions only. It was not part of the pre-registered Select-or-Debate runs, which were fixed before it was available; version 2 in Part 6 adds it.

### Break-even
We passed a detector through the fitted surface. The detector hides a share *t* of wrong answers and a share *r* of right ones, and we computed predicted accuracy for every (t, r).

![F3](figures/F3_breakeven.png)

- **Tying debate** needs t > r.
- **Gaining 2 points** needs t ≈ r + 0.25.
- **Best predicted gain at each detector's best threshold:**

| Detector | Predicted gain over MAD |
|---|---|
| Token confidence (M²(O)) | +1.5 |
| Ask "is it correct?" (M²(S)) | +2.1 |
| P(True) probe | +2.8 |
| Agreement with other samples | +4.7 |
| Maths verifier (PRM) | +4.7 |
| Program check | +4.8 |
| Combiner | +5.0 |
| Oracle | +6.4 |

These are upper bounds, because the threshold is picked on the test split.

**The paper's signals.** They land just above the tie line, inside the ±2-point resolution. That fits the null result in Part 2.

**Better signals.** These are agreement, program checks, the combiner and the verifier. Most of them need extra samples or extra programs.

### Testing it: a real mask with the maths verifier, and keeping the right steps (E10, pre-registered: `notes/preregistration_e9_e10.md`)

The break-even says a mask built on the maths verifier should pay. MAD-M² also hides whole answers, but a wrong answer often starts with correct steps. So we ran two masks with real debates.
- **V (answer level).** Hide an answer if the verifier marks any of its steps as wrong. This is the paper's kind of mask with a better detector.
- **S (step level).** Keep each answer up to its first wrong step, and hide the rest, including its final answer, with a note saying so. If the first step is wrong, the answer is hidden.

**Setup.**
- **Model and questions:** Qwen-7B, all 1,493 maths questions of the old test split (GSM8K, MATH, AIME).
- **Round-1 answers:** the same three first-round answers that MAD and MAD-M² used.
- **Verifier scores:** the step scores we already had from Part 5.
- **Threshold:** a step counts as wrong when the verifier gives it under 50%. This was fixed in advance; nothing was tuned.
- **What was generated:** where neither mask changes anything (670 questions), the context is MAD's, so MAD's result is reused. The other 823 questions were debated again, on the 8 GB card.

**The verifier as a mask.**
- **Wrong answers:** it hides 76% of them (1,154 of 1,521).
- **Right answers:** it hides 10% (294 of 2,958).
- **Gap:** that is 66 percentage points, far past the 25 that the break-even says is needed for a 2-point gain.
- **What the step mask did:** of the answers with a wrong step, 682 were cut in the middle, 572 lost only their final answer, and 194 were hidden from the first step.

**Accuracy, %** (1,493 maths questions):

| Method | All maths | GSM8K | MATH | AIME | The 823 questions a mask changes |
|---|---|---|---|---|---|
| Single answer | 66.3 | 75.2 | 50.3 | 6.1 | 46.5 |
| Vote of 8 | 80.4 | 91.3 | 60.1 | 10.2 | 68.2 |
| Plain debate (MAD) | 79.2 | 91.3 | 55.8 | 10.2 | 66.7 |
| M²(O), paper | 78.8 | 90.6 | 56.6 | 6.1 | 65.4 |
| M²(S), paper | 78.4 | 90.4 | 55.6 | 6.1 | 65.1 |
| **V: hide answers with a wrong step** | 81.3 | 92.6 | 60.9 | 6.1 | 70.5 |
| **S: keep the steps before the first wrong one** | **81.7** | **93.2** | 59.8 | **12.2** | **71.2** |

**The pre-registered tests** (paired; 95% bootstrap interval; exact McNemar test; Holm over the three):

| Test | Difference, points [95% CI] | Only the first right | Only the second right | Holm p | Verdict |
|---|---|---|---|---|---|
| H1 (primary): S − MAD | **+2.5 [+1.3, +3.6]** | 58 | 21 | 0.0001 | confirmed |
| H2: S − V | +0.4 [−0.6, +1.4] | 32 | 26 | 0.51 | no difference shown |
| H3: V − MAD | **+2.1 [+0.9, +3.3]** | 60 | 29 | 0.003 | confirmed |

For reference, S against the vote of 8 is +1.3 [0.0, +2.7] (p = 0.07). The paper's two masks stay at −0.4 and −0.9 against MAD.

**What this says.**
- **Masking works when the detector is good enough.** This is the first mask in this project to beat plain debate significantly, and it is the outcome the break-even predicted. It is not a contradiction of Part 2: the idea of MAD-M² is sound, but its signals are too weak to carry it.
- **But it beats debate, not voting.** On maths, plain debate (79.2%) is already behind a vote of 8 (80.4%). The step mask beats the vote by only 1.3 points [0.0, +2.7] (p = 0.07, not significant) and uses 1.8 times its tokens (6,458 vs 3,660 per question). Letting the verifier pick one of the three first answers, with no debate, reaches 80.2% at 2,753 tokens (Part 6, E11). So the practical lesson on maths is that a strong verifier is worth about 2 points over debate, and that a vote of 8 is already nearly as good; masking is one way to use the verifier, not a reason to debate.
- **Keeping the right steps adds little.** S is ahead of V by 0.4 points (not significant). Most of the gain comes from hiding wrong answers, not from rescuing their right beginnings.
- **The gain is smaller than the break-even suggested** (+2.1 measured for V, against an upper bound of +4.7 at the best threshold). This fits Part 9's finding that the fitted surface overstates how much debate moves.
- **Cost.** One forward pass of a 7B verifier over three answers, with no extra generation, so the debate costs about the same as MAD.
- **Limits.**
  - **Scope:** maths only, since the verifier is a maths model, and one model, Qwen-7B.
  - **Questions:** the old test split, which earlier parts had used. Nothing was tuned here, but a check on fresh questions would make the result firmer.

---

## Part 6. Question 3: Is a good detector better used to skip the debate?

**Earlier work.** Deciding per question whether to debate is not new. DOWN (Eo et al., 2025) accepts one agent's answer when its confidence is high and debates otherwise. iMAD (Fan et al., 2026) trains a classifier on a self-critique to decide. Early-stopping self-consistency (Li et al., 2024) and Adaptive-Consistency (Aggarwal et al., 2023) stop sampling once answers agree, and Snell et al. (2024) spend compute per question by difficulty. Confidence-weighted voting is from Taubenfeld et al. (2025).

**Ours.** The Select-or-Debate policy (stop, select, debate with only the trusted answers, or resample, then a weighted vote over both rounds, with thresholds chosen through the surface); its tests against DOWN-style gating and early stopping at equal cost; versions 2 and 3; and the pre-registered test on fresh questions.

### The method
If a detector is good enough to mask with, it can often tell us that no debate is needed. Select-or-Debate scores the three first-round answers with a learned combiner, then:

1. **Stop.** If all three agree and the top score is at least t_stop, return that answer.
2. **Select.** Otherwise, if the top score is at least t_sel, return the top answer.
3. **Resolve.** If even the top score is below t_keep, draw three fresh answers. When this step is turned off, it debates with all three instead.
4. **Debate.** Otherwise, run round 2 with only the answers scoring at least t_keep. The strongest dissenting answer can be added if it scores at least t_dis.

The final answer is a vote over both rounds, weighted by the scores, in the spirit of confidence-weighted self-consistency (Taubenfeld et al., 2025).

**Closest earlier methods.** DOWN (Eo et al., 2025) also skips the debate when one agent is confident. iMAD (Fan et al., 2026) learns when to debate. Select-or-Debate differs in four ways:
- it looks at all three first-round answers, including whether they agree;
- it can pick one answer without debating;
- when it does debate, it shows only the answers it trusts;
- it votes over both rounds.

**Two combiners:**
- **free:** token-confidence signals and agreement among the three answers. It needs no extra model calls.
- **full:** free plus a P(True) probe (Kadavath et al., 2022) and three short programs on maths questions (Gao et al., 2023).

**Choosing thresholds.** We searched 1,440 policies through the fitted surface, using only the 567 tuning questions. Two policies were fixed before any test run:
- **Full:** best accuracy at MAD's cost. t_stop 0.6, t_sel 0.7, t_keep 0.1.
- **Cheap:** best accuracy at 60% of MAD's cost. t_stop 0.8, t_keep 0.3, t_dis 0.05, resolve on.

**What the full policy does on test questions.** It stops on 41%, selects on 19% and debates on 39%, so 60% of questions get no debate.

### Results (real runs, 2,300 test questions)
| Method | Accuracy [95% CI] | Tokens per question | Difference from MAD |
|---|---|---|---|
| MAD | 67.4 [65.6, 69.3] | 6,631 | – |
| M²(S) | 66.5 | 7,987 | −0.9 [−1.7, −0.1] |
| M²(O) | 66.3 | 4,565 | −1.1 [−2.4, +0.2] |
| SC-8 | 65.9 | 4,302 | −1.5 [−2.9, −0.2] |
| Confidence-weighted vote of 6 | 64.3 | 3,228 | −3.0 [−4.4, −1.7] |
| **Select-or-Debate, full** | **68.3 [66.5, 70.3]** | 6,114 | +1.0 [−0.0, +2.0], p = 0.08 |
| **Select-or-Debate, cheap** | **67.3 [65.4, 69.3]** | **3,972** | −0.0 [−1.2, +1.1] |

Pre-registered comparisons, Holm-corrected over six:

| Comparison | Difference, points [95% CI] | Holm p |
|---|---|---|
| Full vs confidence-weighted vote | +4.0 [+2.7, +5.3] | 1e-8 |
| Full vs M²(S) | +1.9 [+0.7, +3.0] | 0.006 |
| Full vs M²(O) | +2.1 [+0.8, +3.4] | 0.006 |
| Cheap vs confidence-weighted vote | +3.0 [+1.9, +4.2] | 3e-6 |
| Cheap vs M²(S) | +0.9 [−0.3, +2.1] | 0.24 |
| Cheap vs M²(O) | +1.1 [−0.2, +2.4] | 0.24 |

**Not planned in advance.** The cheap version beats SC-8 by 1.5 points [+0.4, +2.6] while using fewer tokens.

### Against earlier ways of deciding when to debate
We added three baselines from earlier work and built them from the same answer pool and MAD runs, so they too are exactly paired. Each was tuned on the 567 tuning questions at the same two budgets as our policies, then scored once on test (`results/e6/e6_baselines.md`).

- **DOWN-style gate** (Eo et al., 2025). The first agent answers. If its confidence is above a threshold, return its answer; otherwise run MAD. We tuned both the signal and the threshold. Our debate branch is plain MAD; DOWN also shows confidence scores to the debaters, which our confidence-tag ablation below suggests changes little.
- **Agreement gate.** If all three first-round answers agree, return that answer; otherwise run MAD. Nothing to tune.
- **Early-stopping self-consistency** (ESC; Li et al., 2024). Draw answers in windows of *w* and stop at the first window whose answers all agree. *w* was tuned on cal.

| Method | Accuracy | Tokens per question | Select-or-Debate cheap minus this [95% CI] | Full minus this |
|---|---|---|---|---|
| DOWN-style gate, tuned at 60% of MAD's cost | 64.7 | 4,005 | **+2.7 [+1.4, +4.0]**, p < 0.001 | +3.7 |
| DOWN-style gate, tuned at MAD's cost | 67.4 | 6,470 | −0.0 [−1.2, +1.1] | +1.0, p = 0.09 |
| ESC, window 4 | 65.9 | 3,646 | **+1.5 [+0.4, +2.6]**, p = 0.01 | +2.5 |
| Agreement gate | 66.7 | 4,833 | +0.7 [−0.5, +1.8], p = 0.28 | **+1.7**, p = 0.001 |
| *Select-or-Debate, cheap* | *67.3* | *3,972* | – | – |
| *Select-or-Debate, full* | *68.3* | *6,114* | – | – |

- **At about 4,000 tokens.** The cheap version beats a DOWN-style gate by 2.7 points. One agent's confidence is a much weaker signal than three answers scored together.
- **The DOWN-style gate at debate's cost** almost always debates. It then scores the same as MAD.
- **A simple agreement rule is a strong baseline.** The cheap version is ahead of it by only 0.7 points (not significant), with 18% fewer tokens. The full version beats it by 1.7 points (p = 0.001).
- **These comparisons were added after the main runs.** They are exploratory and not part of the pre-registered set.

### What matters inside the method
Ablations reuse the same runs and change one part at a time.

| Change | Full | Cheap |
|---|---|---|
| Vote on round 2 only | −0.7 | −0.8 |
| Unweighted vote over both rounds | −1.3 | −1.3 |
| Show all three answers with confidence tags instead of hiding any (round-2 vote) | −0.4 | – |

The weighted vote over both rounds is the part that matters. Showing answers with confidence tags works about as well as hiding them.

### Caveats
- **Against debate.** The gain is +1.0 points, p = 0.08, which is not significant.
- **Prediction vs measurement.** The surface predicted +1.7 for the full policy with round-2-only voting, and we measured +0.3. That is inside the surface's ±2-point resolution.
- **Lenient MMLU-Pro grading.**
  - **The gains shrink.** The full policy's gain over MAD drops to +0.4 [−0.6, +1.5], and the cheap version moves to −1.2 [−2.3, −0.0].
  - **Why:** the combiner was trained on the official grades, so it learned that option-text answers are "wrong". Routing those answers to debate, which repairs the format, is part of its gain under official grading.

### Version 2: lenient labels and the maths verifier (exploratory)
We tried to fix the caveat above and add the best signal from Part 5. Version 2 changes two things:
1. **Lenient labels.** The combiners are trained on lenient MMLU-Pro labels, with option text mapped to its letter.
2. **The maths verifier.** Its lowest and last step scores are added as features on maths questions.

Everything else is unchanged: the policy family, the grid, the fitted surface, the two budgets, and tuning only on the 567 tuning questions. We ran 257 new round-2 contexts on the lab PC; the rest reuse earlier runs (`results/e6v2/`). The test split had already been used for version 1, so this is exploratory.

**The detector improves.** Within-question AUROC under lenient labels:

| Combiner | All questions | Maths only |
|---|---|---|
| Free, retrained on lenient labels | 0.750 | 0.835 |
| Free + verifier | 0.803 | 0.921 |
| Full, retrained on lenient labels | 0.824 | 0.932 |
| Full + verifier | 0.827 | 0.950 |

**Overall accuracy does not.** On all 2,300 test questions with lenient grading:
- **Full version 2:** 70.5% at 6,018 tokens, +0.2 points over MAD [−1.0, +1.4].
- **Cheap version 2:** 69.4% at 3,986 tokens, −0.8 [−2.0, +0.3].
- **Version 1 for comparison:** 70.7% (full) and 69.1% (cheap).

**The reason shows up when maths and MMLU-Pro are split** (lenient grading):

| Comparison | Maths (1,567 questions) | MMLU-Pro (733 questions) |
|---|---|---|
| Full v2 − MAD | **+2.9 [+1.7, +4.0]**, p < 0.001 | −4.7 [−7.2, −2.2], p < 0.001 |
| Full v2 − full v1 | **+1.3 [+0.5, +2.1]**, p = 0.002 | −3.0 [−4.7, −1.4], p = 0.001 |
| SC-8 − MAD | +1.2 [−0.1, +2.5] | −4.0 [−6.9, −1.1] |

- **On maths the verifier works.** Version 2 debates on only 9% of maths questions (version 1: 23%) and is 2.9 points more accurate than debate.
- **On MMLU-Pro, debate itself matters.** Even with lenient grading it beats a vote of 8 by 4 points, so this is not just format repair.
  - **Why version 2 lost there.** Trained on lenient labels, it stopped trusting debate's format repairs. It debated on 49% of MMLU-Pro questions instead of 69%, and that cost accuracy.
- **What this means.** One set of thresholds across both kinds of question trades one off against the other.
  - **Why the surface missed it.** The fitted surface is pooled over all datasets, so it does not see that debate is worth more on MMLU-Pro.
  - **In hindsight.** Using version 2 on maths and plain debate on MMLU-Pro would be about +2 points over MAD overall. We chose that split after seeing test results, so it is not evidence. A fair test needs thresholds tuned per question type on the tuning split.

### Version 3: a pre-registered test on fresh questions
The old test split had been looked at twice, so we ran a clean confirmation (`notes/preregistration_v3.md`).

**What we froze before generating anything** (commit 9a05945):
- **Detector:** the version 2 "free + verifier" combiner, unchanged.
- **Thresholds:** tuned separately for maths and MMLU-Pro on the 567 tuning questions, using real outcomes rather than the fitted surface.
  - **Maths:** take the top answer if its score is at least 0.7, otherwise debate.
  - **MMLU-Pro:** stop if all three agree with a score of at least 0.5, draw three fresh answers if every score is below 0.1, otherwise debate.
- **Fresh questions:** 600 MATH and 400 MMLU-Pro questions drawn at random from the official test files, none used anywhere else in this project.

**One look at the old split first.** On the old split, the frozen policy was 0.7 points behind MAD, because stopping on MMLU-Pro cost 3.5 points. The policy stayed frozen. Before any fresh output was read, we added three comparisons as an addendum (commit f7b79e7).

**Generation.** We generated eight answers, a MAD round 2 and verifier scores for every fresh question:
- **Lab PC:** the answers and the debate round, 215 minutes in total.
- **Kaggle:** the verifier.

No question is missing a record.

| Fresh questions, lenient grading | Accuracy | Tokens per question |
|---|---|---|
| MAD | 56.4 | 8,738 |
| SC-8 | 56.2 | 5,400 |
| Version 3 | 57.1 | 7,059 |
| Version 3 on maths, MAD on MMLU-Pro (addendum) | 57.7 | 8,117 |

| Pre-registered comparison | Difference [95% CI] | Holm p | Result |
|---|---|---|---|
| **Primary:** version 3 − MAD, all 1,000 | +0.7 [−0.7, +2.1] | p = 0.40 | not confirmed |
| Version 3 − MAD, MATH | **+2.2 [+0.7, +3.8]** | 0.03 | confirmed |
| Version 3 − MAD, MMLU-Pro | −1.5 [−4.0, +1.0] | 0.69 | no difference shown |
| Version 3 − SC-8, all | +0.9 [−1.0, +2.8] | 0.69 | no difference shown |
| A1: version 3 on maths, MAD on MMLU-Pro − MAD | **+1.3 [+0.4, +2.3]** | 0.03 | confirmed |
| A2: MAD − SC-8, MMLU-Pro | **+4.8 [+1.5, +8.2]** | 0.03 | confirmed |
| A3: MAD − SC-8, MATH | **−2.8 [−5.3, −0.3]** | 0.04 | confirmed |

**What this shows:**
- **The primary test failed.** As a single policy, version 3 does not significantly beat debate on fresh questions. The MMLU-Pro stop rule, tuned on only 194 questions, gives back most of the maths gain.
- **The task-dependence holds on new data** (Part 8 looks at it across all our runs). It matches the reasoning-vs-knowledge split reported by Kaesberg et al. (2025).
  - **On maths,** voting beats debate, and skipping debate when the detector is confident gains 2.2 points.
  - **On MMLU-Pro,** debate beats voting by about 5 points, which is the same direction and size as on the old split.
- **The rule that follows from this works.** Skip debate on maths when the detector is confident, and always debate on MMLU-Pro. That rule beats debate by 1.3 points on fresh questions.
- **A plain vote of 8 is as good on maths.** It scores 62.2% against 61.5% for version 3, at fewer tokens. So on maths the gain comes from not debating, not from the detector.
- **Strict grading** gives the same ordering: MAD 53.2%, SC-8 51.6%, version 3 54.5%.

### Retuning the MMLU-Pro rule on more questions (E12, pre-registered: `notes/preregistration_e12.md`)

Version 3's MMLU-Pro thresholds were tuned on only 194 questions. To see whether that caused the loss, we tuned them again on those 194 plus 1,000 new MMLU-Pro questions, using the same grid, rule and frozen combiner. We froze the result before generating any test answer. The test set was 800 MMLU-Pro questions the tuning never saw: 400 new ones, plus the 400 of version 3's fresh test. All generation ran on the 8 GB card.

- **Retuned thresholds:** stop when the three answers agree and the top score is at least 0.5 (as before); select at 0.7; resample below 0.2 (was 0.1).
- **On the tuning questions,** no policy in the grid reached plain debate: 50.4% at best, against 52.3%. The pre-registered rule takes the most accurate policy at no more than debate's cost, and it did.

| Method (800 test questions, lenient grading) | Accuracy | Tokens per question |
|---|---|---|
| Plain debate (MAD) | 51.2 | 8,519 |
| Vote of 8 | 47.4 | 5,732 |
| Agreement gate (stop when all three agree, else debate) | 50.4 | 6,065 |
| Version 3's MMLU-Pro rule | 48.5 | 5,975 |
| Retuned rule | 47.5 | 5,446 |

| Pre-registered test | Points [95% CI] | p | Verdict |
|---|---|---|---|
| H1 (primary): retuned no more than 2 points worse than MAD | −3.8 [−5.8, −1.8] | 0.0004 | rejected: worse than MAD |
| H2: retuned beats version 3 | −1.0 [−2.1, +0.1] | Holm 0.27 | no |
| H3: retuned beats the vote of 8 | +0.1 [−2.0, +2.2] | Holm 1 | no |

Strict grading gives the same picture (retuned − MAD: −2.9 [−5.1, −0.6]).

**Where the loss comes from** (exploratory, after scoring, same 800 questions):
- **The final vote.** Debating every question but finishing with version 3's weighted vote over both rounds costs 2.2 points on its own [−3.9, −0.8]. On MMLU-Pro debate corrects round-1 answers, and adding those round-1 answers back into the vote undoes some of the corrections. The weighted vote was designed on maths, where it helps.
- **The stop rule alone** (stop when all three agree with a top score of at least 0.5, otherwise debate and keep debate's own vote) costs only 0.9 points [−1.6, −0.2], for 25% fewer tokens.
- **The tuning questions showed the same pattern:** debate 52.3%, weighted vote over both rounds 50.4%, stop rule then debate's own vote 51.0%.

**What this says.** More tuning data does not rescue the MMLU-Pro half of Select-or-Debate, because the problem is the policy's design, not its thresholds. On MMLU-Pro, the safe rule is the one Part 6 already suggested: always debate, and keep debate's own answer. Every shortcut costs at least about a point.

### Skipping and masking together (E11, exploratory)

The maths verifier helps in two ways in this report: as a skip rule here (version 2), and as a mask (E10, Part 5). Do the two add up? We combined them from existing records, with nothing tuned (`madmm/e11.py`, `results/e11/results.md`). The questions are the 1,493 maths questions of the old test split (Qwen-7B). Both parents were already scored on this split, so this is exploratory.

| Method | Accuracy [95% CI] | Tokens per question | Questions debated |
|---|---|---|---|
| Plain debate (MAD) | 79.2 [77.2, 81.3] | 5,765 | 100% |
| Vote of 8 | 80.4 [78.4, 82.3] | 3,660 | 0% |
| Verifier picks one of the 3 answers, no debate | 80.2 [78.2, 82.2] | 2,753 | 0% |
| S: step mask (E10) | 81.7 [79.8, 83.7] | 6,458 | 100% |
| Skip if all 3 answers agree and pass the verifier, else S | 81.7 [79.8, 83.7] | 5,148 | 62% |
| Select-or-Debate v2 | 82.0 [80.0, 84.0] | 5,516 | 9% |
| Select-or-Debate v2, with S for its debates | 81.9 [80.0, 83.9] | 5,566 | 9% |

**What this shows.**
- **The two uses of the verifier do not stack.** Version 2, the step mask and their combination all land at about 82%, +2.5 to +2.8 points over plain debate. Swapping S into version 2's debates changes it by −0.1 [−0.8, +0.5]. Version 2 debates only 9% of maths questions, so there is little left for a mask to improve.
- **Skipping the safe questions is free.** When all three answers agree and none has a step the verifier rejects, debate never changed the answer in any of these 566 questions. Skipping them keeps S's accuracy exactly, at 20% fewer tokens.
- **Debating still adds something over the verifier alone.** Letting the verifier pick one of the three answers is the cheapest option and is level with plain debate, but it is 1.5 points [−2.8, −0.3] below the step-masked debate.
- **In short,** on maths a good verifier is worth about 2.5 points over debate, whichever way it is used. The cheapest way to get them is to skip what the verifier and the agents agree on, and to debate the rest with a mask or a select rule.

---

## Part 7. Question 4: Does it survive harder conditions?

**Earlier work.** One adversarial agent can pull a debate to a wrong answer (Amayuelas et al., 2024); our planted-answer test follows that idea. JEEBench and its vote-share skip rule are from Arora et al. (2023). Llama 3 is from Grattafiori et al. (2024), and quantile mapping from Panofsky and Brier (1968).

**Ours.** The planted-answer test of masking and a receiver-scored M²(O); detector-based skipping on JEE compared with the JEEBench rule; and moving the detector to Llama without any Llama labels.

### Persuasive wrong answers (Qwen, 473 test questions)
Following the adversarial-agent setting of Amayuelas et al. (2024), we replaced one first-round answer with a fluent, confident wrong solution that argues for a specific wrong answer. 473 of the 500 generated solutions ended on their target answer.

| Method | Clean → with planted answer | Change, points [95% CI] | Planted answer kept |
|---|---|---|---|
| MAD | 60.9 → 42.5 | −18.4 [−22.2, −14.8] | 100% |
| M²(O), as in the paper | 57.9 → 46.5 | −11.4 [−14.8, −8.2] | 34.5% |
| M²(O), scored by the receiving agent | 57.7 → 49.5 | −8.2 [−11.2, −5.3] | 18.8% |
| M²(S) | 59.0 → 47.6 | −11.4 [−14.8, −8.2] | 61.1% |

Masking helps under this attack, but not because it catches the planted answer:
- **M²(O), as in the paper,** keeps the planted answer about a third of the time, which is what keeping one answer in three at random would do.
- **M²(S)** keeps it 61% of the time; it is more robust only because it hides other answers.
- **Scoring each answer under the receiving agent,** instead of the one that wrote it, is the most robust variant.

### JEEBench with negative marking (515 questions)
| Method | Accuracy (partial credit) | Marks on 2022–23 papers |
|---|---|---|
| CoT | 28.7 | 33 |
| SC-8 | 32.9 | 38 |
| MAD | 30.7 | 29 |
| M²(O) | 31.7 | 46 |
| M²(S) | 33.4 | 48 |

M²(S) − MAD is +2.7 points [+0.2, +5.2] (p = 0.04 before correction, 28 vs 14 discordant questions). This is the only clean benchmark where masking beats debate. It would not survive a correction for the number of benchmarks we tested.

**When to skip a question.** JEE takes marks off for wrong answers, so skipping can pay. We tuned a skip threshold on the 2016–21 papers and scored the 2022–23 papers (139 questions, 77 of them negatively marked).

![F6](figures/F6_jee_abstain.png)

- **The JEEBench authors' rule** (Arora et al., 2023; vote share over 8 answers) gains marks on 2016–21 but loses on 2022–23: 38 → 32 marks, −6 [−24, +11].
- **Our detector** separates right from wrong better (AUROC 0.68 vs 0.56) and gains 5 marks: 38 → 43, [−12, +22].
- **Its tuned threshold.** For single-choice questions it is 0.26, close to the 0.25 break-even that +3/−1 marking implies.
- **None of these differences is significant.** There are too few test questions.

### Second model: Llama-3.1-8B-Instruct (499 test questions)
| Method | Accuracy | Tokens per question |
|---|---|---|
| CoT | 44.7 | 885 |
| CoT-SC (vote of 6) | 57.7 | 4,965 |
| SC-8 | **60.5** | 6,538 |
| MAD | 57.3 | 10,831 |
| M²(S) | 56.3 | 13,492 |
| M²(O) | 55.9 | 5,737 |
| Select-or-Debate, cheap (Qwen thresholds) | 57.5 | 6,316 |
| Select-or-Debate, full-accuracy free combiner (Qwen thresholds) | 57.1 | 9,253 |

**Masking.** It again does not beat debate: −1.0 [−3.8, +1.8] for M²(S), −1.4 [−4.6, +1.6] for M²(O).

**Debate vs voting.** On Llama, debate does not beat voting: SC-8 is 3.2 points ahead of MAD at 60% of its tokens. This agrees with Smit et al. (2024) and Choi et al. (2025).

**Moving the detector across models.** The Qwen-trained combiner applied to Llama's raw scores fails, with within-question AUROC 0.632, below agreement alone (0.734). Llama's token log-probabilities sit on a different scale: mean log-probability is −1.8 against −0.28 for Qwen.
- **The fix.** We mapped each Llama feature onto Qwen's distribution by rank (quantile mapping; Panofsky and Brier, 1968), using no Llama labels. This brings AUROC to 0.734, with sensible calibration.
- **Reference.** A combiner retrained on Llama reaches 0.776.
- **Fixed in advance.** We chose this fix before running any policy.

**Select-or-Debate on Llama.** With Qwen's thresholds unchanged, the cheap version ties MAD (+0.2 [−2.8, +3.2]) at 58% of its tokens. It is 3.0 points [−5.6, −0.4] behind SC-8. A policy that decides when to debate cannot win on a model where debating is not worth it.

---

## Part 8. Question 5: Is debate worth it at all, and on which tasks?

**Earlier work.** This was already known. Smit et al. (2024) found that debate does not reliably beat self-consistency (Wang et al., 2023) once both are tuned. Zhang et al. (2025a) tested five debate methods on nine benchmarks and four models; debate did not reliably beat chain-of-thought or self-consistency. Choi et al. (2025) argue that most of debate's gain comes from the majority vote, and Hu et al. (2025) give conditions under which debate does beat the first-round vote. Kaesberg et al. (2025) found that voting suits reasoning tasks and consensus suits knowledge tasks. Wynn et al. (2025) show agents switching from right to wrong answers during debate.

**Ours.** Not the finding. What we add is a pre-registered confirmation on fresh questions, and the same comparison on every dataset and model we ran, including CommonsenseQA.

### Debate minus a vote of 8 answers, everywhere we measured it

| Model | Questions | Task | Debate − vote of 8, points [95% CI] |
|---|---|---|---|
| Qwen-7B | full sets (official grading; Part 2) | GSM8K (1,319) | −0.2 [−1.6, +1.1] |
| | | MATH (488) | **−4.1 [−7.0, −1.4]** |
| | | MMLU-Pro (1,000) | **+6.3 [+3.8, +8.8]** |
| | | AIME (60) | +1.7 [−5.0, +8.3] |
| Qwen-7B | fresh, pre-registered (lenient; Part 6) | MATH (600) | **−2.8 [−5.3, −0.3]** |
| | | MMLU-Pro (400) | **+4.8 [+1.5, +8.2]** |
| Qwen-7B | Part 9 held-out | CommonsenseQA (200) | −0.5 [−4.5, +3.5] |
| Llama-8B | test split (official grading; Part 7) | GSM8K (228) | **−7.0 [−11.4, −2.6]** |
| | | MATH (86) | −1.2 [−9.3, +7.0] |
| | | MMLU-Pro (175) | +0.6 [−5.7, +6.9] |
| Llama-8B | Part 9 held-out | MATH, MMLU-Pro, CommonsenseQA (200 each) | −0.5, −0.5, −3.0 (none significant) |
| Phi-4-mini | Part 9 held-out | MATH, MMLU-Pro, CommonsenseQA (200 each) | +0.5, +4.5, −4.0 (none significant) |
| Qwen-32B | Part 9 held-out | MATH, MMLU-Pro, CommonsenseQA (200 each) | −2.5, +3.5, +0.0 (none significant) |

Bold: the 95% interval excludes zero. Debate also costs more: on the full sets it uses about 1.5 times the tokens of a vote of 8 (Part 2). Per-dataset numbers for the Part 2 and Llama runs are from `results/main/debate_vs_vote.md`; the Qwen-7B MATH and MMLU-Pro questions in Part 9 are a subset of the fresh questions, so they are not listed again.

**What this shows.**
- **The known split holds for Qwen-7B.** Debate beats voting on MMLU-Pro, on the full set and again on fresh questions in a pre-registered test, and loses to it on MATH. This is the reasoning-vs-knowledge split of Kaesberg et al. (2025).
- **It also depends on the model.** For Llama-8B debate never beats the vote, and on GSM8K it loses by 7 points. Phi-4-mini sits in between.
- **Multiple choice is not the whole story.** CommonsenseQA is also multiple choice, but debate is level with or behind the vote for all three models there.
- **So whether to debate is a per-model, per-task question.** That is what Part 9 tries to predict.

---

## Part 9. Question 6: Can we predict a debate before running it?

**Earlier work.** Choi et al. (2025) and Hu et al. (2025) give conditions under which debate beats the first-round vote, and Kaesberg et al. (2025) report which tasks favour voting. Song et al. (2025) show that how much easier checking is than generating differs by task. Zhang et al. (2025a) report that mixing different models helps debate.

**Ours.** Predicting debate, masking and mixed-model debate from a measured response surface; the pre-registered test on four models and three tasks; and the finding that round-2 agents end up agreeing.

Part 8 showed that whether debate beats voting depends on the task and on the model. This part asks whether our response surface (Part 4) can say *in advance*, for a model and a task, how a debate will go. We test that on models and a task the surface has never seen.

### What first suggested it: debate recovers more on multiple choice than the surface predicts

Looking back at the Qwen-7B runs on the old test split, we fitted one surface per task instead of one for all three (`results/e8/qwen7_pertask.md`).

| Task | Pull of one right answer (logit) | Push of one wrong answer (logit) | Measured MAD | Predicted, one surface for all | Predicted, per-task surface |
|---|---|---|---|---|---|
| GSM8K | 3.35 | 0.05 | 91.3 | 88.5 | 92.7 |
| MATH | 1.71 | 0.44 | 55.7 | 60.2 | 56.8 |
| MMLU-Pro | 1.95 | 0.61 | 53.7 | 55.2 | 48.9 |

Per-task surfaces fix GSM8K and MATH but make MMLU-Pro worse. The miss is in one place: hard MMLU-Pro questions (at most 2 of 8 first-round answers right).
- With one right answer among the three agents, debate gets 46% right; the surface predicts 17%, and the vote of 8 gets 3%.
- With no right answer, debate still gets 10%; the surface predicts 1%.

On multiple choice an agent can recognise a right answer it could not produce, and can even reach one nobody proposed by ruling options out. Our original grid never tested this: hard questions were only ever shown (1, 0), (0, 1) and (1, 1), never one right answer next to two wrong ones. Song et al. (2025) describe the general idea, that checking an answer can be easier than producing it, and that the size of that gap depends on the task.

This was a finding on data we had already looked at, so we turned it into a prediction test with new models, a new task and new questions, fixed in advance.

### Design (pre-registered: `notes/preregistration_e8.md`)

- **Models:** Qwen2.5-7B, Llama-3.1-8B, Phi-4-mini (Abouelenin et al., 2025) and Qwen2.5-32B, the last two new to this project.
- **Tasks:** MATH, MMLU-Pro and CommonsenseQA (Talmor et al., 2019), the last new to this project.
- **Questions:** per task, 150 to fit the surface and 200 held out, none used elsewhere in the project. MATH and MMLU-Pro held-out questions are a subset of the fresh questions from Part 6.
- **The full grid.** On every fit question, the agent is shown every mix of c right and e wrong answers (c + e = 1 to 3) that its eight first-round answers allow, two samples each.
- **Two surfaces per model and task.** A uses only the cells our original grid used. B uses the full grid, and picks its form (with or without difficulty interactions) by cross-validation on the fit rows.
- **What is predicted, from first-round answers only:** plain debate, the paper's objective mask M²(O), and a mixed debate where Qwen-7B, Llama-8B and Phi-4-mini each see one first-round answer from each model.
- **Blind cells:** 10 of 12. The two exceptions are Qwen-7B on MATH and MMLU-Pro, whose debate results on these questions were known from Part 6.
- **Frozen:** predictions, code and question lists were committed (commit `4c56909`) before any held-out debate was run.

### Results (all 12 cells)

All 12 cells ran: 10 blind, plus the 2 Qwen-7B cells we knew in advance. The Qwen-32B cells ran last: their first Kaggle session failed its startup check and the weekly GPU quota then ran out, so they ran after the reset, from the predictions frozen in the same commit as the rest. Every cell has all 200 held-out questions.

![F7](figures/F7_e8_predictions.png)

**Debate accuracy, predicted vs measured** (accuracy %, 200 questions per cell):

| Cell | Measured debate [95% CI] | Predicted, B [90%] | Predicted, A | Vote of first 3 | Vote of 8 | Debate − vote of 8 [95% CI] |
|---|---|---|---|---|---|---|
| Qwen-7B, MATH (known) | 62.5 [55.5, 69.0] | 60.1 [58.2, 62.1] | 62.8 | 58.5 | 65.0 | −2.5 [−7.0, +2.0] |
| Qwen-7B, MMLU-Pro (known) | 45.5 [38.5, 52.5] | 44.1 [42.4, 45.9] | 41.8 | 39.5 | 41.0 | +4.5 [−0.5, +9.5] |
| Qwen-7B, CSQA | 79.5 [74.0, 85.0] | 82.7 [80.8, 84.9] | 81.6 | 79.0 | 80.0 | −0.5 [−4.5, +3.5] |
| Llama-8B, MATH | 38.5 [31.5, 45.5] | 29.3 [27.4, 31.8] | 32.0 | 24.0 | 39.0 | −0.5 [−6.0, +5.0] |
| Llama-8B, MMLU-Pro | 34.5 [28.0, 41.0] | 28.3 [26.7, 30.5] | 26.9 | 28.0 | 35.0 | −0.5 [−6.0, +5.0] |
| Llama-8B, CSQA | 74.0 [68.0, 80.0] | 75.8 [74.5, 77.4] | 76.3 | 75.5 | 77.0 | −3.0 [−7.5, +1.5] |
| Phi-4-mini, MATH | 47.0 [40.0, 54.0] | 38.7 [36.2, 41.2] | 34.3 | 31.5 | 46.5 | +0.5 [−5.5, +6.5] |
| Phi-4-mini, MMLU-Pro | 42.5 [35.5, 49.5] | 40.8 [38.4, 43.8] | 41.8 | 36.0 | 38.0 | +4.5 [−1.0, +10.0] |
| Phi-4-mini, CSQA | 67.5 [61.0, 74.0] | 68.1 [65.7, 70.2] | 66.7 | 66.0 | 71.5 | −4.0 [−9.0, +1.0] |
| Qwen-32B, MATH | 78.0 [72.0, 83.5] | 76.1 [75.0, 77.5] | 75.6 | 76.0 | 80.5 | −2.5 [−6.0, +1.0] |
| Qwen-32B, MMLU-Pro | 61.5 [54.5, 68.0] | 58.9 [56.8, 62.0] | 58.6 | 56.0 | 58.0 | +3.5 [−1.5, +9.0] |
| Qwen-32B, CSQA | 88.0 [83.5, 92.5] | 88.1 [87.5, 88.7] | 88.0 | 87.5 | 88.0 | +0.0 [−3.0, +3.0] |

**The pre-registered tests:**

| Hypothesis | What we expected | What happened | Verdict |
|---|---|---|---|
| H1 (primary) | B predicts debate better than A, the transferred Qwen surface, and "no change" | Mean error 3.6 points for B over the 10 blind cells. Better than "no change" (5.4; difference +1.9 [+0.6, +2.6]). Not clearly better than A (3.8; +0.2 [−0.1, +0.7]) or the transferred Qwen surface (3.9; +0.4 [−1.8, +1.9]). | partly |
| H2 | Debate beats the surface by more on multiple choice than on MATH (recognition) | The opposite: 0 of 4 models. The biggest misses are on MATH (Llama +6.5, Phi +12.7 points with surface A). | rejected |
| H3 | The full grid shrinks the multiple-choice misses | 2.5 → 2.2 points | barely |
| H4 | The sign of M²(O) − debate can be predicted | Right in 8 of 10 blind cells. Predicted M²(O) accuracy is off by 2.7 points on average. | yes |
| H5 | Mixed-model debate is at least as good as the best single model (Zhang et al., 2025a) | It beats the vote of its own three first answers on every task, but loses to Qwen-7B's own debate on MATH (−9.5 [−15.5, −4.0]); MMLU-Pro −3.0 [−9.0, +3.5]; CSQA +1.5 [−2.5, +6.0]. | no, on MATH |
| H6 | The surface tells when debate beats the vote of 8 | Correlation 0.37; sign right in 7 of 10. A router that follows it scores 62.1%, against 61.1% for always debating and 61.4% for always voting. | no |

**What this says.**
- **The surface is a usable forecaster, but not yet a decision tool.** Fitted on 150 questions per cell, it predicts debate accuracy on new questions to within about 3.6 points, against 5.4 for assuming debate changes nothing. It does best on the strongest model: the three Qwen-32B cells miss by 1.9, 2.6 and 0.1 points. That is still not enough to tell debate from a vote: in these 12 cells, debate and the vote of 8 never differ significantly (−4.0 to +4.5 points), so there is little to predict.
- **The detail of our model is not shown to help.** It beats only the weakest comparison, "debate changes nothing". The simpler original grid (A, 3.8 points) and the surface transferred from Qwen (3.9) do about as well; neither difference is significant. What the test supports is that a measured surface of this kind forecasts debate, not that our version of it is better than simpler ones.
- **Recognition was the wrong explanation.** The retrospective MMLU-Pro miss did not generalise. The misses are largest on MATH, for the two weaker models (Llama-8B and Phi-4-mini).
- **Masking failed again.** Across three model families, four model sizes up to 32B and a task new to the project, M²(O) never beats plain debate significantly (−4.0 to +1.0 points in all 12 cells). This is the strongest support in this report for the Part 2 finding about the paper's signals; with a maths verifier instead, masking does pay (Part 5).
- **Mixing models.** Debate among three different small models does better than voting their first answers, but on MATH it is worse than letting the strongest of the three debate with itself.

### Where the predictions go wrong (exploratory, after scoring)

These checks were chosen after seeing the results, so they explain rather than confirm (`results/e8/exploratory.md`).

1. **The three agents do not answer independently.** The prediction takes one agent's chance of being right and assumes three agents vote independently. That makes debate more decisive than it is. In fact, after reading the same three answers, the agents usually end up on the same answer, so debate accuracy tracks one agent's accuracy. With two right answers shown, one Llama agent is right 84% of the time on MATH; independent voting would give 94%; debate gets 88%. Dropping the majority step lowers the mean error from 3.6 to 2.6 points (10 blind cells).
2. **The surface is too steep on new questions** (F7b). Over the 12 cells, it predicts that one right answer among three lifts an agent to 40% (measured 46%), and two right answers to 91% (measured 83%). Agents rescue a little more, and keep a right majority less often, than the fit questions suggested.
3. **Debate's vote can be right with only one right agent.** When the two wrong agents disagree, the vote can still land on the right answer. This adds up to 4.5 points (Llama, MATH) that the pre-registered formula counts as wrong.

All three are fixable in the model itself, and the next version should be tested on new questions before anything is claimed.

### A corrected model, tested on new questions (E9, pre-registered: `notes/preregistration_e9_e10.md`)

We built the three fixes into a new predictor, C, fitted only on E8 data (`madmm/e9.py`, frozen in `results/e9/predictor.json`):
- **One agent's accuracy** comes from the same kind of surface as B, refitted on the E8 grid together with the real E8 debates, so that it is no longer too steep.
- **Agreement.** The number of right agents among three, K, is drawn from a beta-binomial instead of three independent coin flips. Its correlation ρ, fitted per task, is 0.32 on MATH, 0.38 on MMLU-Pro and 0.56 on CSQA. ρ = 0 would be independent agents; ρ = 1 would be three copies of one agent.
- **The vote** is right with the rate counted on E8 debates for each K. With one right agent it is right 26% of the time on MATH, 15% on MMLU-Pro and 4% on CSQA, because the two wrong agents often disagree.
- **Prediction:** P(debate right) = Σ_k P(K = k) · P(vote right | K = k).

On the E8 data it was fitted on, C misses by 0.9 points against B's 3.9, but that is not a test. The test uses 600 new questions (200 each of MATH, MMLU-Pro and CSQA), with Qwen-7B and Llama-8B on the 8 GB card. Predictions were committed from the first-round answers before any debate ran.

**Results** (`results/e9/results.md`). 26 Llama debates (13 on MATH, 13 on MMLU-Pro) could not run: their prompts were longer than the 8,192-token limit of the 8 GB card. As fixed in advance, they are dropped from their cells, leaving 1,174 questions.

| Cell | Measured debate | One agent, measured | Predicted, C | Predicted, B | B per agent | Vote of 3 | Vote of 8 | Debate − vote of 8 [95% CI] |
|---|---|---|---|---|---|---|---|---|
| Qwen-7B, MATH | 60.0 | 59.7 | 60.2 | 57.9 | 57.8 | 56.5 | 62.0 | −2.0 [−5.5, +1.5] |
| Qwen-7B, MMLU-Pro | 54.0 | 51.8 | 49.8 | 49.8 | 51.4 | 48.0 | 51.0 | +3.0 [−2.5, +9.0] |
| Qwen-7B, CSQA | 78.0 | 78.0 | 75.5 | 80.2 | 80.0 | 75.0 | 77.5 | +0.5 [−3.0, +4.0] |
| Llama-8B, MATH (187) | 34.8 | 34.2 | 37.3 | 30.0 | 31.6 | 27.3 | 41.2 | **−6.4 [−11.8, −1.6]** |
| Llama-8B, MMLU-Pro (187) | 36.9 | 36.7 | 37.7 | 32.8 | 34.5 | 34.8 | 39.0 | −2.1 [−7.0, +2.7] |
| Llama-8B, CSQA | 71.5 | 70.8 | 68.5 | 70.8 | 70.8 | 69.5 | 72.5 | −1.0 [−4.5, +2.5] |

| Hypothesis | Result | Verdict |
|---|---|---|
| H1 (primary): C has a lower per-question Brier score than B | 0.0722 against 0.0769; B − C = +0.0047 [+0.0008, +0.0085] | confirmed |
| H2: C has a lower mean error than B and than "no change" | 2.2 points, against 3.0 for B (+0.8 [−1.5, +2.4]) and 4.0 for no change (+1.8 [−0.4, +3.5]) | lower, not shown with 6 cells |
| H3: C beats "B per agent" | Both miss by 2.2 points; Brier difference +0.0014 [−0.0015, +0.0042] | no |
| H4 (descriptive): C tells when debate beats the vote of 8 | r = 0.60, sign right in 4 of 6. C predicted the vote of 8 to win everywhere, so its router is "always vote": 57.2%, against 55.9% for always debating | weakly |

**What this says.**
- **The corrected model predicts better than the E8 model**, the pre-registered primary test. Its predictions miss measured debate by 2.2 points on average, against 3.6 for the E8 model on E8's blind cells.
- **The gain comes from one fix.** Treating debate as one agent's accuracy (B per agent) does just as well. Modelling how much the agents agree, and the vote's tie behaviour, adds nothing measurable. The agents' agreement shows again in the measured columns: one agent's accuracy is within 2.2 points of debate's in every cell.
- **B also did better here than in E8** (3.0 against 3.6 points), so part of the improvement is that these 1,174 questions were easier to predict.
- **Debate against the vote of 8.** Debate does not beat the vote of 8 significantly in any cell, and it loses on Llama-8B MATH (−6.4 points). That is the pattern the condition below predicts. Predicting the sign per cell remains out of reach, because the gaps are too small for 200 questions to resolve.
- **Deviation from the frozen code.** The evaluation script printed the mean of the bootstrap draws instead of the point estimate of each difference. We corrected that display; the intervals and verdicts did not change. The same correction moved three E8 numbers above by up to 0.4 points.

### When should debate beat a vote? A condition from the measured surface (ours)

Choi et al. (2025) and Hu et al. (2025) state conditions under which debate helps, in terms of quantities that are hard to measure. With a fitted model of how one agent reacts to what it is shown, the same question can be answered with measured numbers (`madmm/debate_theory.py`, `results/theory/debate_gain.md`).

**The condition.** Take a question where each first-round answer is right with chance p. The three agents are shown c right answers, where c follows a binomial with 3 draws and chance p. Predictor C gives the chance D(c, p) that debate ends right. The first-round vote of those three answers is right with chance w3(c), counted on E8 first rounds. Then:

- **Gain over the vote of 3** = Σ_c P(c) · (D(c, p) − w3(c)) = rescue − loss.
  - **Rescue** counts questions with 0 or 1 right answers that debate fixes.
  - **Loss** counts questions with 2 or 3 right answers that debate breaks.
- **When agents mostly agree**, this reduces to a rule of thumb: debate pays when (1 − p) · (π(1) − w3(1)) > p · (1 − π(2)). Here π(c) is one agent's chance of ending right when shown c right answers. In words: debate pays when an agent shown one right answer among two wrong ones adopts it more often than an agent shown two right answers abandons them.
- **The vote of 8** is modelled the same way. It is right with chance g8(n) when n of its 8 answers are right, again counted on E8 first rounds.

![F8](figures/F8_debate_theory.png)

**How the vote behaves** (E8 first rounds, three models):

| Task | Vote of 3 right, with 0 / 1 / 2 / 3 of 3 right | Vote of 8 right, with 1 / 2 / 3 / 4 of 8 right |
|---|---|---|
| MATH | 0 / 28 / 99 / 100% | 8 / 62 / 86 / 99% |
| MMLU-Pro | 0 / 17 / 100 / 100% | 0 / 13 / 55 / 87% |
| CSQA | 0 / 15 / 100 / 100% | 0 / 2 / 29 / 86% |

**Predicted gain of debate** (points; p is the chance one first-round answer is right):

| Cell | Beats the vote of 3 for p in | Gain over vote of 3 at p = 0.3 / 0.5 | Beats the vote of 8 for p in | Gain over vote of 8 at p = 0.1 / 0.3 / 0.5 |
|---|---|---|---|---|
| Qwen-7B, MATH | 0.12–0.98 | +11.9 / +17.4 | never | −6.5 / −15.7 / −11.9 |
| Qwen-7B, MMLU-Pro | 0.02–0.94 | +6.4 / +6.1 | 0.02–0.30 | +6.8 / +0.1 / −11.0 |
| Qwen-7B, CSQA | 0.02–0.78 | +3.7 / +3.2 | 0.02–0.38 | +7.2 / +6.7 / −7.4 |
| Llama-8B, MATH | 0.04–0.94 | +21.4 / +22.2 | never | −0.9 / −6.1 / −7.1 |
| Llama-8B, MMLU-Pro | 0.02–0.78 | +8.1 / +6.4 | 0.02–0.32 | +7.9 / +1.8 / −10.7 |
| Llama-8B, CSQA | 0.02–0.20 | −0.6 / −2.4 | 0.02–0.32 | +5.4 / +2.4 / −13.0 |
| Phi-4-mini, MATH | 0.02–0.88 | +20.8 / +17.6 | 0.02–0.18 | +5.0 / −6.7 / −11.7 |
| Phi-4-mini, MMLU-Pro | 0.02–0.92 | +10.7 / +11.1 | 0.02–0.36 | +7.4 / +4.3 / −6.0 |
| Phi-4-mini, CSQA | 0.02–0.80 | +8.3 / +6.8 | 0.02–0.44 | +9.9 / +11.3 / −3.8 |

**What it says.**
- **Against the vote of its own three answers, debate wins almost everywhere.** It loses only on easy questions, and in one cell (Llama-8B on CSQA) it wins only on the hardest. The gain is largest on maths (+12 to +22 points in the middle range). With one right answer among three, the maths vote is right only 28% of the time, while the agents often adopt the right answer.
- **Against the vote of 8, debate wins only on hard multiple-choice questions.** On MMLU-Pro and CSQA it wins while p is below about 0.3–0.44. On maths it never wins for Qwen-7B or Llama-8B, and for Phi-4-mini only below 0.18.
- **The reason is how wrong answers spread (F8a).** Wrong maths answers are free-form numbers that rarely match each other. A right answer that appears twice among eight therefore often has the most votes, and the vote of 8 is then right 62% of the time. Wrong multiple-choice answers bunch on the same tempting option. With two right answers among eight, the vote is right only 13% of the time on MMLU-Pro and 2% on CSQA. Debate's strength is rescuing hard questions, and on maths the vote of 8 already rescues them.
- **In the middle range (p around 0.5–0.7) the vote of 8 is predicted to win in every cell,** at worst by 7 to 17 points, because it sees eight answers and debate sees three. A question where half the answers are right almost always has a right plurality among eight, but often not among three.
- **This explains the task split of Part 8** (Qwen-7B: debate wins on MMLU-Pro and loses on maths). It also explains why the overall gap between debate and the vote of 8 is so small (Part 9): a gain on hard questions and a loss on middling ones largely cancel. And it matches what the fresh test of Part 6 found: on maths a plain vote of 8 is as good as anything, so skip the debate; on MMLU-Pro, debate.

**Check against measured data.** We binned the E8 held-out questions by p, estimated from the eight first-round answers, and compared measured debate minus the vote of 3 with the prediction. Over the 42 bins with at least 10 questions, the correlation is r = 0.63. The sign agrees in 25 of 42 bins; in 9 of the 17 that disagree, the measured gain is exactly zero. This is the data C was fitted on, so it only checks consistency. **On the new E9 questions** (out of sample), the correlation over the 30 bins with at least 10 questions is r = 0.57. The sign agrees in 15 of 30, and in 8 of the 15 that disagree the measured gain is exactly zero. So the condition carries over to new questions about as well as it fits the old ones, though bin by bin it is noisy.

**Limits.** The condition treats the first-round answers to a question as independent draws with one chance p. The curves at the extremes rest on few questions, and the vote rates are pooled over three models.

---

## Part 10. Conclusions, what it took, and what comes next

### What we found

In the order we asked:

1. **Reproduction (Part 2).** MAD-M² reproduces under its own protocol, but the gain disappears on the full benchmark sets and on a second model.
2. **The assumption (Part 4, ours).** Assumption 2.1 has the wrong shape. One correct answer nearly decides the outcome, and wrong answers mainly dilute correct ones.
3. **Mask quality (Part 5, ours).** Masking only pays with a detector that hides wrong answers about 25 points more often than right ones. The paper's signals are far from that. A maths verifier is well past it, and in a pre-registered test, masking with it beats plain debate on maths by 2.1 points; keeping the right steps of a partly wrong answer brings that to 2.5, though the extra is not significant. On maths, though, a vote of 8 is already ahead of debate, and the best mask beats the vote by only 1.3 points (not significant) at 1.8 times its tokens. The result shows that the paper's idea works with a strong checker; it does not make masked debate the best method on maths. It covers one model and questions earlier parts had used.
4. **Skipping the debate (Part 6, similar work exists).** A good detector is better used to decide whether to debate. Select-or-Debate beats both MAD-M² variants by about 2 points, ties plain debate, and in its cheap form does so with 40% fewer tokens. At equal cost it also beats a DOWN-style confidence gate and early-stopping self-consistency. In the pre-registered fresh test, the single policy did not beat debate (+0.7, p = 0.4); its maths half did (+2.2, Holm p = 0.03). On maths, skipping with the verifier and masking with it do not stack: both are worth about 2.5 points, and skipping the questions the agents and the verifier agree on saves 20% of the masked debate's tokens at no cost (exploratory). On MMLU-Pro, retuning on 1,194 questions did not help: the retuned rule loses 3.8 points to debate on 800 test questions (pre-registered), mainly because its final vote mixes round-1 answers back in.
5. **Harder conditions (Part 7, ours).** One persuasive wrong answer costs debate 18 points, and the paper's mask keeps it about as often as chance would. On JEE, our detector's skip rule gains marks where the JEEBench rule loses them (not significant). On Llama, masking again fails and debate loses to voting.
6. **Is debate worth it (Part 8, already known).** It depends on the task and the model: for Qwen-7B debate wins on MMLU-Pro and loses on maths, confirmed on fresh questions; for Llama-8B it never wins. This confirms Kaesberg et al. (2025) and Choi et al. (2025).
7. **Predicting debate (Part 9, ours).** A response surface measured on 150 questions predicts debate accuracy on new questions, for new models and a new task, to within about 3.6 points (pre-registered, all 12 cells, up to Qwen-32B), against 5.4 for assuming debate changes nothing. Two simpler versions of the surface do about as well, and the predictions cannot yet tell when debate beats a vote of 8. Our own "recognition" explanation was rejected, and masking failed in all 12 cells. Round-2 agents end up agreeing; a corrected model that allows for this misses by 2.2 points on 1,174 further new questions and beats the first model on the pre-registered Brier test, though simply equating debate with one agent's accuracy does as well. A condition derived from the surface explains when debate should beat a vote: only on hard questions where wrong answers bunch on one option, as on multiple choice, and not on free-form maths, where the vote of 8 already rescues hard questions.

### What it took

| Resource | What it is | Used for |
|---|---|---|
| Notebook GPU sessions | Two NVIDIA T4 GPUs (16 GB each, a 2018 design), at most 12 hours per session and 30 GPU-hours per week, two sessions at a time | The full-scale debates, the Llama runs, the maths verifier, and the Phi-4-mini and Qwen-32B runs: 12 sessions, about 56 hours |
| One desktop GPU | An NVIDIA RTX 3050 with 8 GB, shared with other projects | JEE, the planted-answer test, Select-or-Debate runs, the fresh questions, half of the Llama grid, the Qwen-7B runs of Part 9, the verifier-mask debates (Part 5), the MMLU-Pro retuning test (Part 6) and the corrected-model test (Part 9): about 52 hours of generation |
| Models | 3.8B to 32B parameters, 4-bit except Phi-4-mini | Every model had to fit in 16 GB, or 32 GB across both T4s for Qwen-32B |
| Output | About 240,000 generated answers, about 92 million output tokens | |

These limits shaped the work:
- **Memory.** Every model had to fit in 16 GB, so we used 4-bit 7B–8B models and checked the effect of quantization on 100 questions (Part 2). Qwen-32B needed both T4s at once.
- **Session length.** Sessions end after 12 hours, so every run writes checkpoints and resumes. The longest job, the Llama grid, ran forwards on the 8 GB card and backwards on the T4s at the same time, and the two halves were merged.
- **Weekly limit.** A stale queued session once used up the weekly GPU allowance, so the Qwen-32B debates of Part 9 waited a week for it to reset.
- **Sharing answers.** One pool of eight answers per question was generated once and replayed for every method (Part 2). Besides making comparisons exactly paired, this cut the first-round answers needed per question from 24 (one set per method) to 8.

### What stronger results would need

| To show | What it needs | Rough size |
|---|---|---|
| Whether debate beats voting for one model on one task | More questions per cell. Debate and a vote of 8 disagree on about 14% of questions, so 200 questions detect only a 7-point gap; a 3-point gap needs about 1,200, a 2-point gap about 2,700 | About 6 times the Part 9 held-out runs: some 120 more hours on our hardware, or roughly a day on one 80 GB A100 |
| Whether the findings hold for stronger models | 70B models need about 40 GB at 4-bit; full precision doubles memory | One 80 GB GPU, or two 48 GB GPUs |
| Whether they hold for reasoning models | Outputs of 16k–32k tokens instead of our 4,096 cap (the paper allowed 24,064) | 5–10 times our tokens per answer: about a week on one 80 GB GPU |
| Whether they hold for commercial models | API access | Very roughly $50–500 per model per 1,000 questions |

### Limitations

- **Models.** Parts 2–8 use one main model (Qwen2.5-7B) and a second (Llama-3.1-8B), both 4-bit. The full-precision check covers only 100 GSM8K questions. Part 9 adds Phi-4-mini and Qwen2.5-32B (4-bit), but only for predicting debate; the earlier parts were not repeated on them.
- **Context limit on the 8 GB card.** The corrected-model test (Part 9) ran Llama debates with an 8,192-token limit instead of 16,384; 26 of 1,200 prompts were too long and were dropped.
- **Part 9 sample size.** 200 held-out questions per cell gives 95% intervals of about ±7 points on a cell's debate accuracy, so differences between debate and voting within a cell are hard to detect.
- **Token cap.** We capped outputs at 4,096 tokens; the paper allowed 24,064. 133 of 3,992 Llama answers hit the cap; Qwen almost never did.
- **Shared pool.** Round 1 comes from a shared pool rather than fresh samples per method. It matches the paper's sampling distribution but not its exact samples.
- **Surface resolution.** The fitted surface resolves about ±2 points; only the real runs in Part 6 count as evidence.
- **Contamination.** GSM8K, MATH and MMLU-Pro are public and may have been seen in training. This may relate to the unexplained GSM8K single-agent gap.
- **Small sets.** AIME (60 questions) and the JEE test years (139 questions) are too small to separate methods.
- **Grading sensitivity.** The Select-or-Debate margin over MAD depends on how MMLU-Pro option-text answers are graded.
- **Repeated use of the test split.** Versions 2 and 3 were looked at on the old test split after version 1. Only the fresh-question test is a clean confirmation.

### Next steps

All of these need compute or access we did not have. The five earlier items that were within our resources are done and in the report: a theory of when debate beats a vote and a corrected debate model (Part 9), step-level masking (Part 5), skipping combined with masking, and retuning the MMLU-Pro rule on more questions (both Part 6). The resource figures are rough estimates; for scale, Part 9 used about 34 hours of two T4 GPUs and 13 hours of the 8 GB card.

| Next step | What it would show | Why it matters | What it needs | Builds on |
|---|---|---|---|---|
| **Reasoning models** (e.g. DeepSeek-R1 distills, Qwen3 in thinking mode) | Whether the response surface and the task split survive models that already check their own work at length | High: these are the models people now use; if debate stops paying for them, the question changes | Outputs of 16k–32k tokens, about 5–10× our tokens per answer: roughly a week on one 80 GB A100, or a few hundred dollars of API time | DeepSeek-AI (2025); Yang et al. (2025) |
| **Larger and API models** (70B open models, commercial APIs) | Whether the surface and its predictions hold for much stronger models, and whether debate beats voting at the top end | High: our largest model is 32B and 4-bit, and it was predicted best of the four, so stronger models may be the easier case | 70B at 4-bit needs about 40 GB of GPU memory (one 80 GB A100); APIs cost very roughly $50–500 per model per 1,000 questions | Grattafiori et al. (2024); Yang et al. (2024) |
| **More kinds of task**: code with unit tests (HumanEval, LiveCodeBench) and hard science multiple choice (GPQA) | Whether checking-is-easier-than-producing tasks are where debate pays, as the generation–verification gap suggests | High: it would turn the maths-vs-multiple-choice split into a general rule | A sandbox to run generated code; similar GPU time to E8 per task; LiveCodeBench also limits contamination | Chen et al. (2021); Jain et al. (2025); Rein et al. (2024); Song et al. (2025) |
| **A bigger grid** | Tighter surfaces: more fit questions per cell and every model on every task | Medium: our cells have about 150 fit questions, so per-cell errors are a few points | About 3–4× the E8 GPU time | Our E3 and E8 design |
| **Head-to-head with recent adaptive-debate methods**: DOWN, iMAD, LASE, MasRouter, Minority Sentinel | Whether a surface-based router beats methods built for the same job, on the same answers | High for a paper: reviewers will ask for it | Re-implementing each (code is not public for all); iMAD and MasRouter need training; modest GPU time on our shared pool | Eo et al. (2025); Fan et al. (2026); Yoa et al. (2026); Yue et al. (2025); He et al. (2026) |
| **Mixed-model debate at scale** | Which mixes of models help, for example one strong and two weak agents | Medium–high: our test covers one mix of three small models | Several models in memory at once: two or more 24 GB GPUs | Zhang et al. (2025a) |
| **The verifier mask on fresh questions and other models** | Whether the +2.1 to +2.5 points of Part 5 hold beyond the old test split and Qwen-7B | High: it is the one setting where masking beat debate | New first-round answers and verifier scores; the verifier needs a 16 GB GPU, about one T4 session per 1,000 questions | Our Part 5; Zhang et al. (2025b) |
| **A verifier for other tasks** | Whether a general reward model or a learned checker can do for multiple choice what the maths verifier does for maths | Medium–high: masking is otherwise limited to tasks with a strong checker | A general-purpose reward model and similar GPU time to Part 5's runs | Lightman et al. (2024); Song et al. (2025) |

---

## References

- Abouelenin, A., et al. (Microsoft) (2025). Phi-4-Mini technical report: Compact yet powerful multimodal language models via mixture-of-LoRAs. arXiv:2503.01743.
- Aggarwal, P., Madaan, A., Yang, Y., and Mausam (2023). Let's sample step by step: Adaptive-Consistency for efficient reasoning and coding with LLMs. *EMNLP 2023*.
- Amayuelas, A., Yang, X., Antoniades, A., Hua, W., Pan, L., and Wang, W. Y. (2024). MultiAgent collaboration attack: Investigating adversarial attacks in large language model collaborations via debate. *Findings of EMNLP 2024*.
- Arora, D., Singh, H. G., and Mausam (2023). Have LLMs advanced enough? A challenging problem solving benchmark for large language models (JEEBench). *EMNLP 2023*.
- Chen, M., et al. (2021). Evaluating large language models trained on code (HumanEval). arXiv:2107.03374.
- Chen, W., Ma, X., Wang, X., and Cohen, W. W. (2023). Program of thoughts prompting: Disentangling computation from reasoning for numerical reasoning tasks. *TMLR*.
- Choi, H. K., Zhu, X., and Li, S. (2025). Debate or vote: Which yields better decisions in multi-agent large language models? *NeurIPS 2025*.
- Cobbe, K., Kosaraju, V., Bavarian, M., et al. (2021). Training verifiers to solve math word problems (GSM8K). arXiv:2110.14168.
- DeepSeek-AI (2025). DeepSeek-R1: Incentivizing reasoning capability in LLMs via reinforcement learning. arXiv:2501.12948. Published as Guo, D., et al. (2025), *Nature* 645, 633–638.
- Du, Y., Li, S., Torralba, A., Tenenbaum, J. B., and Mordatch, I. (2024). Improving factuality and reasoning in language models through multiagent debate. *ICML 2024*. arXiv:2305.14325.
- Efron, B., and Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- Eo, S., Moon, H., Zi, E. H., Park, C., and Lim, H. (2025). Debate only when necessary: Adaptive multiagent collaboration for efficient LLM reasoning (DOWN). arXiv:2504.05047.
- Fan, W., Yoon, J., and Ji, B. (2026). iMAD: Intelligent multi-agent debate for efficient and accurate LLM inference. *AAAI 2026*. arXiv:2511.11306.
- Fu, Y., Wang, X., Tian, Y., and Zhao, J. (2025). Deep think with confidence (DeepConf). arXiv:2508.15260.
- Gao, L., Madaan, A., Zhou, S., Alon, U., Liu, P., Yang, Y., Callan, J., and Neubig, G. (2023). PAL: Program-aided language models. *ICML 2023*.
- Grattafiori, A., Dubey, A., et al. (2024). The Llama 3 herd of models. arXiv:2407.21783.
- He, C., et al. (2026). Minority Sentinel: When to overturn majority voting in multi-agent LLM debates. arXiv:2606.29270.
- Hanley, J. A., and McNeil, B. J. (1982). The meaning and use of the area under a receiver operating characteristic (ROC) curve. *Radiology*, 143(1).
- Hendrycks, D., Burns, C., Kadavath, S., Arora, A., Basart, S., Tang, E., Song, D., and Steinhardt, J. (2021). Measuring mathematical problem solving with the MATH dataset. *NeurIPS 2021 Datasets and Benchmarks*.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2).
- Hu, T., Tan, Z., Wang, S., Qu, H., and Chen, T. (2025). Multi-agent debate for LLM judges with adaptive stability detection. *NeurIPS 2025*. arXiv:2510.12697.
- Jain, N., et al. (2025). LiveCodeBench: Holistic and contamination free evaluation of large language models for code. *ICLR 2025*.
- Kadavath, S., Conerly, T., Askell, A., et al. (2022). Language models (mostly) know what they know. arXiv:2207.05221.
- Kaesberg, L. B., Becker, J., Wahle, J. P., Ruas, T., and Gipp, B. (2025). Voting or consensus? Decision-making in multi-agent debate. *Findings of ACL 2025*.
- Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J., Zhang, H., and Stoica, I. (2023). Efficient memory management for large language model serving with PagedAttention (vLLM). *SOSP 2023*.
- Li, Y., Yuan, P., Feng, S., Pan, B., Wang, X., Sun, B., Wang, H., and Li, K. (2024). Escape sky-high cost: Early-stopping self-consistency for multi-step reasoning. *ICLR 2024*.
- Lightman, H., Kosaraju, V., Burda, Y., Edwards, H., Baker, B., Lee, T., Leike, J., Schulman, J., Sutskever, I., and Cobbe, K. (2024). Let's verify step by step. *ICLR 2024*.
- Lin, J., Tang, J., Tang, H., Yang, S., Chen, W.-M., Wang, W.-C., Xiao, G., Dang, X., Gan, C., and Han, S. (2024). AWQ: Activation-aware weight quantization for LLM compression and acceleration. *MLSys 2024*.
- McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, 12(2).
- Panofsky, H. A., and Brier, G. W. (1968). *Some Applications of Statistics to Meteorology*. Pennsylvania State University.
- Rein, D., et al. (2024). GPQA: A graduate-level Google-proof Q&A benchmark. *COLM 2024*. arXiv:2311.12022.
- Smit, A. P., Grinsztajn, N., Duckworth, P., Barrett, T. D., and Pretorius, A. (2024). Should we be going MAD? A look at multi-agent debate strategies for LLMs. *ICML 2024*.
- Snell, C., Lee, J., Xu, K., and Kumar, A. (2024). Scaling LLM test-time compute optimally can be more effective than scaling model parameters. arXiv:2408.03314.
- Song, Y., Zhang, H., Eisenach, C., Kakade, S., Foster, D., and Ghai, U. (2025). Mind the gap: Examining the self-improvement capabilities of large language models. *ICLR 2025*.
- Talmor, A., Herzig, J., Lourie, N., and Berant, J. (2019). CommonsenseQA: A question answering challenge targeting commonsense knowledge. *NAACL 2019*.
- Taubenfeld, A., Sheffer, T., Ofek, E., Feder, A., Goldstein, A., Gekhman, Z., and Yona, G. (2025). Confidence improves self-consistency in LLMs. arXiv:2502.06233.
- Tian, H., Feng, X., Zhao, Z., Zhu, X., Yan, R., and Han, B. (2026). Multi-agent debate with memory masking (MAD-M²). *ICLR 2026*. arXiv:2603.20215.
- Tian, K., Mitchell, E., Zhou, A., Sharma, A., Rafailov, R., Yao, H., Finn, C., and Manning, C. D. (2023). Just ask for calibration: Strategies for eliciting calibrated confidence scores from language models fine-tuned with human feedback. *EMNLP 2023*.
- Wang, X., Wei, J., Schuurmans, D., Le, Q., Chi, E., Narang, S., Chowdhery, A., and Zhou, D. (2023). Self-consistency improves chain of thought reasoning in language models. *ICLR 2023*.
- Wang, Y., Ma, X., Zhang, G., et al. (2024). MMLU-Pro: A more robust and challenging multi-task language understanding benchmark. *NeurIPS 2024 Datasets and Benchmarks*.
- Wei, J., Wang, X., Schuurmans, D., Bosma, M., Ichter, B., Xia, F., Chi, E., Le, Q., and Zhou, D. (2022). Chain-of-thought prompting elicits reasoning in large language models. *NeurIPS 2022*.
- Wynn, A., Satija, H., and Hadfield, G. (2025). Talk isn't always cheap: Understanding failure modes in multi-agent debate. *ICML 2025 Workshop on Multi-Agent Systems*. arXiv:2509.05396.
- Yang, A., Yang, B., Zhang, B., et al. (Qwen Team) (2024). Qwen2.5 technical report. arXiv:2412.15115.
- Yang, A., et al. (Qwen Team) (2025). Qwen3 technical report. arXiv:2505.09388.
- Yoa, S., Sim, Y. S., Yoon, S., Yoon, S., Kim, D., Lee, S., Kim, B., and Lee, J. (2026). Efficient multi-agent reasoning via confidence-guided adaptive debate (LASE). *ICML 2026*.
- Yue, Y., Zhang, G., Liu, B., Wan, G., Wang, K., Cheng, D., and Qi, Y. (2025). MasRouter: Learning to route LLMs for multi-agent systems. *ACL 2025*.
- Zhang, H., Cui, Z., Chen, J., Wang, X., Zhang, Q., Wang, Z., Wu, D., and Hu, S. (2025a). Stop overvaluing multi-agent debate: We must rethink evaluation and embrace model heterogeneity. arXiv:2502.08788.
- Zhang, Z., Zheng, C., Wu, Y., Zhang, B., Lin, R., Yu, B., Liu, D., Zhou, J., and Lin, J. (2025b). The lessons of developing process reward models in mathematical reasoning (Qwen2.5-Math-PRM). arXiv:2501.07301.

AIME 2024 and 2025 problems are from the American Invitational Mathematics Examination (Mathematical Association of America).

---

## Appendix: reproducibility
**Code.**
- `madmm/` holds all code. The official prompts, parser and grader are vendored unchanged in `madmm/ref_src/`.
- The engine is vLLM 0.33.0. Every run writes resumable JSONL checkpoints.

**Compute.**
- **Kaggle, 2× T4:** five sessions of 136, 539, 480, 134 and 41 minutes (22.2 hours), plus a 20-minute sixth for the fresh-question verifier. They ran the answer pool; debate replays, grid and oracle; the Llama debates with P(True) and programs; the Llama Select-or-Debate contexts with the fp16 check; and the maths verifier.
- **Kaggle, Part 9:** five sessions of 571, 383, 147, 682 and 240 minutes (33.7 hours): first-round answers for Llama, Phi-4 and Qwen-32B; the Phi-4 and Qwen-32B grids; the second half of the Llama grid; the held-out debates and mixed-model answers for Phi-4 and Llama; and, after a failed 9-minute attempt and the weekly reset, the Qwen-32B held-out debates (two T4s together).
- **Lab PC, RTX 3050:** the JEEBench runs, the injection test, the Llama pool and the 1,457 Select-or-Debate requests on Qwen (125 minutes) the 257 version-2 requests (15 minutes), and the fresh-question answers and debates (123 + 92 minutes). For Part 9: the Qwen-7B first-round answers and grid (54 + 110 minutes), the first half of the Llama grid (546 minutes), and the Qwen-7B held-out debates and the last 216 mixed-model answers (37 + 17 minutes).

**Files.**
- Tables: `results/*/*.md`
- Figures: `report/figures/` (regenerate with `python -m madmm.figures report/figures`)
- Slides: `report/slides/MAD-M2_project.pptx`, built by `report/deck/build_deck.js` from `report/deck/data.json`, which `report/deck/deck_data.py` reads from the result tables.
- Day-by-day log: `notes/progress.md`

**Pipeline:**

```
python -m madmm.build_jobs pool                                          # 8-answer pool jobs
python -m madmm.build_round2 stage1 'results/main/pool/*.jsonl' <jobs>   # MAD, M2(O), M2(S) checks
python -m madmm.build_round2 stage2 <pool> <checks> <jobs>               # M2(S) round 2
python -m madmm.build_e3e4 <pool> <jobs>                                 # grid and oracle
python -m madmm.build_e5 ptrue|program ...                               # extra detector signals
python -m madmm.prm build kaggle/code_ds/jobs/prm.jsonl                  # maths verifier jobs
python -m madmm.run_programs <program_out> <scratch> results/e5/prog_outputs.json
python -m madmm.report_e2 results/main                                   # Part 2 tables
python -m madmm.analyze_e3e4 results/main 'results/e2/out/e3e4/*.jsonl' results/main/e3_meta.json results/main/e3e4_tables.md
python -m madmm.e5_detectors results/e5                                  # detector table, break-even
python -m madmm.e6_policy search results/e6 && python -m madmm.e6_policy jobs results/e6 <jobs>
python -m madmm.e6_eval results/e6 'results/e6/out/*.jsonl' results/e6/e6_real.md
python -m madmm.mmlu_lenient results/e6/mmlu_lenient.md
python -m madmm.e6_baselines results/e6/e6_baselines.md                  # DOWN-style, agreement gate, ESC
python -m madmm.e6_v2 search results/e6v2 <jobs> && python -m madmm.e6_v2 eval results/e6v2 'results/e6v2/out/*.jsonl'
python -m madmm.e6_v3 tune results/e6v3 && python -m madmm.e6_v3 fresh results/fresh   # freeze, pick fresh questions
python -m madmm.e6_v3 madjobs results/fresh <pool.jsonl> && python -m madmm.e6_v3 evalfresh results/fresh <pool> <mad> <prm>
python -m madmm.analyze_e7 results/e7 results/e7/e7_injection.md
python -m madmm.report_jee ... && python -m madmm.jee_abstain results/jee results/jee
python -m madmm.llama_transfer offline|eval results/llama/sod ...
python -m madmm.fullprec results/fullprec/fp16.jsonl results/fullprec/fullprec.md
python -m madmm.e8 select && python -m madmm.e8 pertask                 # Part 9: questions, retrospective surfaces
python -m madmm.e8 grid <model>                                          # full (c, e) grid jobs, per model
python -m madmm.e8 predict                                               # fit surfaces A and B, write frozen predictions
python -m madmm.e8 round2 <model> && python -m madmm.e8 het              # held-out debate, M2(O) and mixed-model jobs
python -m madmm.debate_vs_vote                                     # Part 8 table
python -m madmm.e8 eval && python -m madmm.e8_explore                    # scoring, then the post-hoc analysis
python -m madmm.figures report/figures
python report/deck/deck_data.py && node report/deck/build_deck.js
```
