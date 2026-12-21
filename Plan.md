Beyond MAD-M²: a 3-week reproduction and extension plan
Nov 16, 2026 · Naveensurya V, Sachet Vijay, Swarnotaj Kundu
The plan in brief
In three weeks, on free hardware, you can deliver three things the paper does not have: a full-scale audit of its results, a measured replacement for its theory, and a masking method whose error detector is tested instead of assumed.
The idea. MAD-M² treats masking as a prompt trick. This plan treats it as an error-detection problem with two measurable parts:
1.  The response surface: how an agent's accuracy changes with the number of correct and wrong answers placed in its context.
2.  The detector: how well a signal separates correct answers from wrong ones, as a true-positive and false-positive rate.
With both measured, you can predict the accuracy of any masked debate before running it. You can also compute the minimum detector quality at which masking beats plain voting at equal cost.
#
Contribution
What you produce
Why it goes beyond the paper
1
Audit
Table 1 re-run on full test sets, with confidence intervals and equal-token baselines
The paper uses 100 questions per run and reports gains smaller than its own standard deviations
2
Response surface
Accuracy measured for every mix of correct and wrong memories, with a fitted model
Assumption 2.1 is never tested, and gives probability 1 whenever no wrong memory is shown, even when no memory is shown at all
3
Break-even curve
One figure: the detector quality needed to beat self-consistency, with each real detector plotted on it
Turns "does masking help?" into a number read off a plot
4
Method
A calibrated detector built from near-free signals, plus a policy for when to debate, what to hide and how to vote
The paper's detectors are a same-model yes/no and a single perplexity ranking
5
Stress tests
Injected persuasive wrong answers; JEE-Advanced problems scored with negative marking
The paper tests only naturally occurring errors on standard benchmarks
What makes it affordable. Generate once, replay many times. A pool of first-round answers per question is produced one time and cached with token log-probabilities. Every later experiment reuses it, and about half of them need no GPU.
What I can't promise. Whether the new method beats self-consistency is an empirical question. The plan is built so that contributions 1 to 3 stand as findings either way.
Compute budget
The whole plan needs about 63 of the roughly 90 Kaggle GPU-hours you get in three weeks, with your 8 GB card as overflow. That figure rests on a speed estimate you must measure on day 1.
Resource
What it is
Use it for
Kaggle
2 × T4 (16 GB each), about 30 GPU-hours a week, sessions up to 12 hours, 20 GB of saved disk
All main experiments, run as background versions so the tab can close
Local 8 GB GPU
Holds a 7B model at 4-bit (about 4.4 GB) with 4 to 8 parallel requests
Debugging, self-contained side experiments, overnight runs
CPU, Kaggle or laptop
No quota
Grading, detector training, simulation, plots, code-execution checks
Model setup. Qwen2.5-7B-Instruct in 4-bit AWQ, one vLLM server per T4, 16 to 24 concurrent requests each. Temperature 1.0 as in the paper, at most 2,048 new tokens, token log-probabilities saved for every answer. The full-precision model is 14.25 GiB and does not fit one T4, so a small full-precision run across both GPUs measures what quantization costs.
Planning speed: 250 output tokens per second per session, or 0.9M tokens an hour. Two measurements bracket it: 22.6 tokens/s for this exact model on one T4 with a single request, and 112 tokens/s for a 7B model on Kaggle's two T4s at 8 concurrent requests. The 250 figure is my extrapolation to about 40 concurrent requests across two servers. Rescale every row below with: hours = tokens ÷ (measured tokens/s × 3,600).
Step
Output tokens
Kaggle hours
Day-1 speed test and smoke tests
n/a
2
Answer pool: 8 samples for each of 2,869 core questions
7.6M
8.5
The paper's three debate variants, second round, full core set
9.9M
13
Response-surface grid
2.6M
3.5
Oracle masking, mixed questions only
1.1M
1.3
Detector signals: P(True) pass, program check, maths verifier
1.1M
5
New-method ablations and validation runs
5.7M
6.5
Injected-error stress test
2.3M
2.6
JEEBench: pool plus three methods
5.3M
5.8
Second model family, 500 questions
2.1M
2.3
Full-precision check
0.2M
0.5
Buffer for crashes and reruns
n/a
12
Total
37.9M
63
Hours include an allowance for reading long prompts in the second round. Tokens per answer are my estimates (GSM8K 250, MATH 450, MMLU-Pro 350, AIME 900, JEEBench 600); replace them with day-1 measurements.
Three choices keep the bill this low.
• Generate once. One cached pool supplies the single-answer baseline, the 6-sample vote and the first round of every debate variant.
• Simulate before spending. Once the response surface is fitted, any masking policy can be scored on the pool with no GPU. Only the best two or three are run for real.
• Debate only where it can matter. The new method skips the second round on questions where the first round is unanimous and confident.
If measured speed is below 150 tokens/s, cut in this order: move JEEBench and the second model to the local GPU, reduce MMLU-Pro from 1,000 to 500 questions, pool 6 samples instead of 8.
Two rules. Never mix engines or quantization formats inside one comparison table. Write results to a JSONL file every 50 questions and make every script resumable, because sessions die.
Research questions and hypotheses
Six questions, each with a prediction you commit to the repository before the test split is touched.
#
Question
Prediction to test
Settled by
Q1
Do the paper's gains survive full test sets and equal token budgets?
MAD-M² does not beat 6-sample voting on the pooled core set, and its edge over plain debate sits inside the 95% interval on most benchmarks
Audit
Q2
How does accuracy respond to the mix of memories shown?
Correct memories raise accuracy and wrong ones lower it, both depending on question difficulty. The paper's model, which counts wrong memories only, fits held-out data worse
Response surface
Q3
How much can any masking rule gain?
Perfect masking helps only on questions whose first round is split, so the gain is capped by their share
Oracle run
Q4
Can a signal tell right from wrong answers to the same question?
Self-evaluation and perplexity discriminate weakly within a question. A combiner with a verifier and a program check does clearly better
Detector benchmark
Q5
Once you have a detector, is the second round needed?
Above a precision threshold, returning the detector's top answer matches masked debate at about half the tokens
Select-versus-debate test
Q6
Does masking defend against a persuasive wrong answer?
Plain debate drops sharply under injection. Re-scoring by the receiver cuts the damage; the sender's own confidence does not
Stress test
Why Q5 is the centre of the project. Suppose the mask keeps one memory, and that memory is correct with probability π. Write f(1,0) for accuracy when an agent is shown one correct memory and f(0,1) when it is shown one wrong memory. Debating after the mask beats simply returning the kept answer only when:
(1-\pi)\, f(0,1) \;>\; \pi\,\bigl(1 - f(1,0)\bigr)
The left side is wrong memories the agent resists. The right side is correct memories it fails to adopt. As π approaches 1 the left side vanishes, so the better the mask, the less the debate adds.
The paper's objective variant keeps the single lowest-perplexity answer and then debates. The zero-cost alternative, returning that answer directly, is not among its baselines. This plan measures every quantity in the inequality.
Experiments
Eight experiments: three reproduce and audit, three build the new measurements, two apply them under pressure.
The fitted surface from the grid feeds the simulation, and the simulation decides which policies earn GPU time.
ID
Experiment
What you run
What comes out
Kaggle hours
E0
Setup
The repo's prompts, data and grader behind your own resumable harness; a speed test
Measured tokens/s and a rescaled budget
2
E1
Answer pool
8 first-round answers for each core question, log-probabilities saved
The cache every later experiment reads
8.5
E2
Reproduction and audit
Second round for MAD, M²(S) and M²(O); other baselines from the pool
Your table beside the paper's Table 1; a full-set table with intervals
13.5
E3
Response surface
Second-round answers under controlled mixes of correct and wrong memories
A fitted surface and a test of Assumption 2.1
3.5
E4
Oracle ceiling
Masking with ground-truth labels
The upper bound on any masking rule
1.3
E5
Detector benchmark
Seven signals scored on the pool; a combiner trained on a calibration split
Discrimination per signal; the break-even figure
5
E6
Policy search and validation
Policies simulated offline; the best two or three run for real
Main results table and ablations
6.5
E7
Stress tests
Injected wrong answers; JEEBench with negative marking; a second model family
Robustness and real-world tables
10.7
E2: reproduce first, then audit
Use the repo's own loader with seeds 41 to 45 so your 100-question subsets match the paper's. These are the numbers to match for Qwen2.5-7B-Instruct, from the paper's Table 1 (accuracy, %):
Method
AIME24
AIME25
MMLU-Pro
MATH
GSM8K
CoT
3.3
3.3
36.0 ± 6.3
49.2 ± 3.8
64.8 ± 5.4
CoT-SC, 6 samples
10.0
10.0
39.2 ± 4.0
58.0 ± 1.0
83.6 ± 3.9
MAD
13.3
6.7
43.0 ± 2.2
55.6 ± 3.7
91.8 ± 2.4
MAD-M² (S)
13.3
3.3
43.6 ± 2.3
56.8 ± 2.1
89.0 ± 4.0
MAD-M² (O)
6.7
6.7
42.4 ± 5.3
54.2 ± 2.6
89.0 ± 2.0
Then run five audit checks the paper does not report:
1.  Scale. Re-score every method on the full core set with confidence intervals.
2.  Equal cost. Compare at equal input-plus-output tokens, not equal number of generations.
3.  Parse failures. On GSM8K the paper has CoT at 64.8, 6-sample voting at 83.6 and debate at 91.8. A gap that wide suggests many single answers fail by slips or unparseable output at temperature 1.0. Count them per method.
4.  Flips. Count correct-to-wrong and wrong-to-correct changes between rounds.
5.  Missing baselines. Add two that cost nothing from the pool: a confidence-weighted vote, and returning the lowest-perplexity answer with no second round.
E3: the response-surface grid
• Contested set: 200 questions whose pool holds at least 3 correct and 3 wrong answers.
• Cells: show c correct and e wrong memories with c + e ≤ 3. That gives nine cells, two samples each, memory order shuffled. The empty cell (0,0) is the pool itself.
• Wide set: 400 questions with at least one answer of each kind, cells (1,0), (0,1) and (1,1), so easy and hard questions are covered.
• Also record whether the wrong memories agree with each other.
Fit the model below, where p_q is the share of correct answers in the question's pool:
\operatorname{logit} f_q(c,e) = \operatorname{logit} p_q + \beta_c\, c - \beta_e\, e + \beta_{ce}\, c\, e
Compare it on held-out questions with the paper's Assumption 2.1:
f(e) = e^{-\alpha e}
E5: detectors and the break-even figure
Signal
Cost
Idea from
Verbal YES / NO / NOT SURE
Already produced in E2
The paper, subjective masking
Mean token log-probability
Free from the pool
The paper, objective masking
Weakest-segment and tail confidence
Free from the pool
DeepConf
Share of pool answers that agree
Free from the pool
Self-consistency
P(True): probability of YES as the next token
One forward pass per answer
CISC
Program check, maths only
Three short programs per question, run on CPU
Program-of-thought
Verifier model, maths only
One forward pass through Qwen2.5-Math-PRM-7B
Process reward models
Combiner over all of the above
CPU, trained on the calibration split
This project
Score each by within-question discrimination: across pairs of one correct and one wrong answer to the same question, how often the correct one scores higher. Pooled AUROC rewards knowing which questions are easy, which a mask cannot use.
For the break-even figure, take a detector that masks wrong answers at rate t and correct ones at rate r. The kept counts are c′ ~ Binomial(c, 1 − r) and e′ ~ Binomial(e, 1 − t), and predicted accuracy is:
\mathrm{Acc}(t,r) = \mathbb{E}_{q}\,\mathbb{E}_{c,e}\,\mathbb{E}_{c',e'}\Bigl[\Pr\bigl(\text{majority of } N \text{ correct} \mid f_q(c',e')\bigr)\Bigr]
Draw the contour where this equals 6-sample voting accuracy, then overlay each detector's curve. A detector is useful only where its curve crosses above the contour.
E7: stress tests
• Injected error. For 500 questions, have the model write a convincing solution that ends in the pool's most common wrong answer, and swap it in for one memory. Compare the accuracy drop across MAD, M²(S), M²(O) and your method. Injected text carries no trustworthy log-probabilities, so the receiver must re-score it, which is what a deployed system faces.
• JEEBench with negative marking. Score under the exam scheme: +3 or −1 for single-correct, +4 or −2 for multi-correct with +1 per correct option on partial answers. Abstain below a confidence threshold tuned on 2016 to 2021 and tested on 2022 to 2023, as the JEEBench authors did. Their threshold used vote share over 8 samples, which is exactly your pool size, so the comparison with your detector is direct.
• Second model family. Repeat the pool, MAD and your method on 500 questions, and test whether a combiner trained on Qwen transfers.
Proposed method: Select-or-Debate
The method is a decision rule: score every first-round answer, then choose per question whether to stop, select, debate over a filtered context, or solve again. The name is a working title.
1.  Score. The combiner from E5 gives each first-round answer a calibrated probability of being correct.
2.  Decide.
    ◦ Stop when all agents agree and the probability clears a high threshold. Return the answer with no second round.
    ◦ Select when one answer clears the selection threshold. Return it.
    ◦ Debate otherwise, over a filtered context. Keep answers above the keep threshold, always keep the best one, and keep the best dissenting answer if it clears a lower bar. Tag each kept memory as high or medium confidence.
    ◦ Solve again with no memories when nothing clears the keep threshold. Debating over answers you believe are wrong is the worst cell of the response surface.
3.  Aggregate. Take a confidence-weighted vote over all answers from both rounds, not a plain vote over the last round.
4.  Tune. Choose the thresholds on the calibration split by maximising predicted accuracy per token under the fitted surface. This step needs no GPU.
Every baseline is a point in this policy space. That is what lets one fitted surface rank them all before anything is run.
Setting
Recovers
Keep everything, always debate
MAD
Keep answers labelled YES, always debate
MAD-M² (S)
Keep the single lowest-perplexity answer, always debate
MAD-M² (O)
Never debate, confidence-weighted vote
CISC and DeepConf-style voting
Never debate, plain vote
CoT-SC
Ablations, one switch each: hard mask against confidence tags; with and without the dissent rule; with and without the stop rule; last-round vote against all-round weighted vote; combiner against the best single signal.
Stretch goal: cut a memory at the first step the verifier scores low and keep the prefix, instead of dropping the whole answer. Finding the first wrong step is known to be hard, so attempt this only if week 2 ends early.
Models, datasets and statistics
One solver model carries the whole study, so every comparison is like for like; a second family and a verifier are added only where they answer a specific question.
Role
Model
Why
Runs on
Main solver
Qwen2.5-7B-Instruct, 4-bit AWQ
The paper's main small model
Kaggle
Maths verifier
Qwen2.5-Math-PRM-7B
A trained step scorer of T4 size; its authors report it beats 8-sample majority voting when used to pick answers
Kaggle, forward pass only
Second family
Gemma-3-4B-IT or Llama-3.1-8B-Instruct
Both appear in 2026 follow-up studies; tests whether the detector transfers
Local GPU or Kaggle
Left out
QwQ-32B
A 32B reasoning model with very long outputs is beyond this budget; say so in the report
Not run
Check that a 4-bit build of the second model exists before you commit to it. Free API tiers can supply a stronger judge on a small sample, but Groq's free plan allows about 200,000 tokens a day per model and such limits change, so keep them out of core results.
Dataset
Questions used
Note
GSM8K
The full test file in the repo, about 1,319
The paper samples 100 per run
MATH
The union of the paper's five seed subsets, up to 500
Lets you report both the paper's protocol and a pooled result
MMLU-Pro
The same union, topped up to 1,000
Ten answer options per question
AIME 2024 and 2025
All 60
One question is 3.3 points on either year
JEEBench
All 515: 110 single-correct, 186 multi-correct, 82 integer, 137 numeric
Text only; its authors removed problems with diagrams
Split. Hash question ids into 20% calibration and 80% test. Fit the combiner and every threshold on calibration only, and run the test split once.
What you measure
How
Accuracy
Percent correct with a 95% bootstrap interval over questions, 10,000 resamples
Method against method
Paired bootstrap of the difference and McNemar's exact test, Holm-corrected over the four primary comparisons
Cost
Input plus output tokens per question; accuracy at equal tokens
Debate dynamics
Correct-to-wrong and wrong-to-correct counts per round
Detector
Within-question discrimination, AUROC, expected calibration error
Selective answering
Risk-coverage curve; JEE exam score with abstention
Surface fit
Held-out log-loss against the paper's model
The four primary comparisons: M² against MAD; M² against 6-sample voting; Select-or-Debate against the confidence-weighted vote; Select-or-Debate against M².
What scale buys. On about 2,300 pooled test questions, the 95% interval on a paired difference is roughly ±1.6 points. On 100 questions it is roughly ±7.6. Both figures assume 15% of questions change outcome between two methods, which is my assumption until you measure it.
A limit to state openly. These benchmarks are probably in the model's training data. Comparisons between methods on the same model still hold; absolute accuracies say less.
Three-week schedule
Experiments stop on Dec 3, 2026, which leaves three days for writing. The dates assume you start today and submit on Dec 6, 2026; shift them if your deadline differs.
Bars are blocks of work. Diamonds are the two gates, the results freeze and submission.
Week 1, 16 to 22 November: reproduce and build the pool
Kaggle budget: 24 hours.
[ ] Clone the repo and lift its prompts, data files and grader into a resumable harness
[ ] Speed test at 8, 16, 24 and 32 concurrent requests; rescale the budget table
[ ] Commit the hypotheses and the calibration/test split before any test-split run
[ ] Generate the answer pool with log-probabilities
[ ] Full-precision check on 100 GSM8K questions
[ ] Second round for MAD, M²(S) and M²(O)
[ ] Local GPU, overnight: JEEBench pool
[ ] Gate 1, Nov 22, 2026**:** your table beside the paper's Table 1, the parse-failure count and the flip counts exist
Week 2, 23 to 29 November: measure and model
Kaggle budget: 16 hours.
[ ] Response-surface grid and oracle run
[ ] Fit the surface and compare it with Assumption 2.1
[ ] Compute detector signals, train the combiner, build the discrimination table
[ ] Draw the break-even figure and run the offline policy search
[ ] Ablations and validation runs
[ ] Gate 2, Nov 29, 2026**:** the break-even figure and the main results table exist
Week 3, 30 November to 6 December: stress-test and write
Kaggle budget: 11 hours, plus the 12-hour buffer.
[ ] Injected-error test
[ ] Second model family
[ ] JEEBench second round and the negative-marking analysis
[ ] Results freeze: reruns only from here
[ ] Report, slides and a README with the exact commands
[ ] Dry run of the talk, then submit
If Gate 1 slips by more than two days, drop the second model family and JEEBench and keep everything else.
Risks and fallbacks
The biggest risk is speed, and you will know it by the end of day 1.
Risk
Early sign
Fallback
Throughput below plan
Day-1 test under 150 tokens/s
Apply the cuts in the compute section. Also try a llama.cpp server with a GGUF build: in one T4 benchmark it ran single requests at 31.1 tokens/s against vLLM's 22.6
The repo pins vLLM 0.6.3, which may not install on today's Kaggle image
pip errors
Keep the repo's prompts, data and grader. Serve the model with a current vLLM or llama.cpp behind the same OpenAI-style API
Your numbers differ from Table 1
Gaps beyond the paper's ± values
Check answer parsing, temperature, the token cap and quantization. If the gap stays, report it: a careful non-replication is a result
Grading errors on MATH
A hand check of 50 answers disagrees with the grader
Fix the grader and re-grade from saved outputs, which needs no GPU
Too few contested questions for the grid
Fewer than 200 qualify
Top the pool up to 12 samples on near-miss questions and pool across benchmarks
Select-or-Debate does not beat the weighted vote
Validation table
Report Q5 as the finding: a good mask makes the debate redundant
A session dies mid-run
Kaggle version fails
Resume from the JSONL checkpoint; save outputs as a Kaggle dataset after every run
Time runs short
A gate slips
Cut in this order: second model, JEEBench, injection test, ablations. Never cut E1 to E5
Report outline and what to show
Open the talk with the break-even figure, because it carries the whole argument on one slide.
1.  Claims. One paragraph: what reproduced, what did not, what you added.
2.  The paper. Its method, its theory and its Table 1 in half a page.
3.  Reproduction. Your table beside theirs under their protocol.
4.  Audit. Full sets, intervals, equal tokens, parse failures, flips, the two missing baselines.
5.  Response surface. The measured surface against Assumption 2.1.
6.  Detectors. The discrimination table and the break-even figure.
7.  Select-or-Debate. The rule, the main results and the ablations.
8.  Stress tests. Injection, JEEBench with negative marking, second model.
9.  Limitations. Quantization, one main model, benchmark contamination, estimates you could not verify.
10.  Reproducibility. Seeds, configs, GPU-hours used and the exact commands.
Figure
Shows
F1
The pipeline: one pool, many replays
F2
Heat map of accuracy by number of correct and wrong memories
F3
Break-even contour with each detector's curve
F4
Accuracy against tokens for every method
F5
Flips per round, by method
F6
JEE exam score against the abstention threshold
Open question for your professor: ask for the marking rubric, and whether a careful negative replication counts as a full result. The answer decides how much of week 3 goes to the new method and how much to the audit.
Related work map
Confidence-aware debate is a crowded area by late 2026, so the plan's claim to novelty rests on measurement: the response surface, the break-even curve and the select-versus-debate test.
Paper
What it found
How this plan uses it or differs
MAD-M², ICLR 2026
Masking wrong memories between rounds; theory under Assumption 2.1
The paper you reproduce and audit
Debate or Vote, NeurIPS 2025
Debate alone does not raise expected accuracy. With labels, locking in correct answers lifted Qwen2.5-7B from 0.769 (voting) to 0.824
Shows headroom exists. You try to reach it with a detector instead of labels
Multi-LLM Debate, NeurIPS 2024
Quality pruning, diversity pruning and misconception refutation
Earlier pruning of debate context; cite it as prior art the paper omits
R²-MAD, 2026
Used MAD-M² as a baseline: 0.501 average on Qwen2.5-7B against 0.571 for plain debate
Independent evidence for your audit; tags memories instead of deleting them
Demystifying MAD, ACL Findings 2026
Diverse starting answers and confidence-weighted updates let debate beat voting
Closest in spirit. You measure the update behaviour instead of assuming it, and add stop and select
ConfMAD, EMNLP Findings 2025
Agents state calibrated confidence during debate
Source of the soft-tag variant
Hear Both Sides, 2026
Keep the messages that disagree most; calls uncertainty filtering unreliable
The opposite bet to masking. Your dissent rule tests it head to head
The Cost of Consensus, 2026
At 7 to 8B, isolated self-correction beats same-model debate; voting discards correct answers already generated
Motivates the one-memory cell and the all-round vote
Not All Flips Are Conformity, 2026
Flip rates mix conformity with spontaneous instability
Why the grid includes an empty cell as a control
BenchForm, ICLR 2025
Conformity grows with the size of the wrong majority
Precedent for a dose-response. Yours adds correct memories, full rationales and a predictive model
Most LLM Conformity Needs No Speaker, 2026
Repeating a wrong answer in the prompt flips models almost as often as attributing it to peers
Why you record whether wrong memories agree
Minority Sentinel, 2026
A classifier on debate logs decides when to overturn the majority; recovered 1.7 of a possible 10 points
Nearest to your break-even idea, applied after debate instead of to masking before it
When Helping Hurts, 2026
A condition for when debate helps, for data cleaning
Precedent for a benefit condition. Yours is for masked reasoning debate
CISC, ACL Findings 2025
Confidence-weighted voting cuts samples by over 40%; introduces within-question discrimination
Your detector metric and your strongest no-debate baseline
DeepConf, 2025
Weakest-segment and tail confidence separate right from wrong better than the mean
Three of your detector signals
Qwen2.5-Math-PRM and ProcessBench
A 7B step scorer; a benchmark showing first-error detection is hard
Your verifier signal, and the reason step-level masking is a stretch goal
MultiAgent Collaboration Attack, 2024
One persuasive adversary can sharply cut debate accuracy
Design of the injection test
M3MAD-Bench, 2026
In 17% of failures a correct answer appeared but the final vote missed it
Supports voting over all rounds
JEEBench, EMNLP 2023
515 JEE-Advanced problems; thresholding on vote share reduces negative marks
The real-world test and its baseline
LASE and AceMAD, 2026
Debate only when it matters; peer prediction to break the martingale
Other routes to the same goal; cite as alternatives
On novelty. I searched and did not find a paper that measures this correct-by-wrong response surface in the MAD-M² setting, or that derives a detector break-even from it. Treat that as not found, not as proven absent, and search again before you claim it in the report.
Sources
Papers are linked in the related work table. Compute and tooling facts come from these pages:
• MAD-M² code repository: file list, pinned dependencies, the 100-question sampling
• Kaggle Notebooks limits, checked November 2026: weekly GPU quota, 12-hour sessions, 20 GB of saved disk
• Ollama against vLLM on a T4: 31.1 and 22.6 tokens/s for single requests, and model sizes
• kaggle-vllm dual-T4 case study: 112 tokens/s at 8 concurrent requests. I read this from a search excerpt; the page itself did not load
• Free LLM API tiers, November 2026: Groq free-plan limits, also from a search excerpt
What I did not verify.
• I read the repo's README and entry script, not the files under src/. On day 1, confirm how memories are passed to agents, what happens when every memory is masked, and how perplexity is computed.
• For AceMAD, LASE, Hear Both Sides and The Cost of Consensus I read the abstract page only.
• Nothing here has been run. Every throughput and token figure is an estimate until your day-1 test.