# E5. Detector benchmark (Qwen2.5-7B pool, test split: 2,300 questions x 8 answers)

Within-question AUROC = how often a correct answer outscores a wrong answer to the same question (what a mask can use). Pooled AUROC also rewards knowing which questions are easy.

| Signal | pooled AUROC | within-q AUROC (8 answers) | within-q AUROC, agents 0-2 | within-q, maths only | # pairs (8) |
|---|---|---|---|---|---|
| verbal | 0.612 | 0.639 | 0.639 | 0.672 | 1588 |
| repo_ppl | 0.613 | 0.653 | 0.640 | 0.716 | 15567 |
| mean_lp | 0.614 | 0.631 | 0.632 | 0.690 | 15567 |
| mean_conf | 0.637 | 0.676 | 0.678 | 0.749 | 15567 |
| lowest_group_conf | 0.675 | 0.570 | 0.562 | 0.598 | 15567 |
| tail_conf | 0.623 | 0.676 | 0.674 | 0.748 | 15567 |
| bottom10_conf | 0.665 | 0.594 | 0.591 | 0.630 | 15567 |
| neg_len | 0.648 | 0.367 | 0.350 | 0.310 | 15567 |
| agreement | 0.881 | 0.843 | 0.847 | 0.915 | 15567 |
| ptrue | 0.760 | 0.737 | 0.738 | 0.804 | 15567 |
| program | 0.911 | 0.890 | 0.898 | 0.890 | 10924 |
| prm | 0.911 | 0.906 | 0.906 | 0.906 | 1128 |
| prm_last | 0.868 | 0.906 | 0.906 | 0.906 | 1128 |
| combiner | 0.939 | 0.862 | 0.865 | 0.944 | 15567 |

verbal exists only for agents 0-2; program only for maths sets (NaN elsewhere, excluded from that row). prm = Qwen2.5-Math-PRM-7B, minimum step reward (prm_last = reward of the final-answer step); maths sets, agents 0-2 only, so it is not part of the combiner.

## Break-even (fitted E3 surface, test split, 3 agents, majority of 3)

Surface check: predicted MAD 66.6% vs measured 67.4%; oracle mask predicted 73.0%. Measured 6-sample voting 64.6%, SC-8 65.9%, M2(S) 66.5%, M2(O) 66.3%.

Best operating point of each detector as a mask (threshold chosen on test for the upper bound):

| Detector | best predicted acc | correct masked r | wrong masked t | Δ vs predicted MAD (pp) |
|---|---|---|---|---|
| combiner | 71.6 | 0.07 | 0.76 | +5.0 |
| program | 71.5 | 0.13 | 0.91 | +4.8 |
| prm | 71.3 | 0.10 | 0.76 | +4.7 |
| agreement | 71.3 | 0.04 | 0.64 | +4.7 |
| prm_last | 70.7 | 0.14 | 0.69 | +4.0 |
| ptrue | 69.4 | 0.18 | 0.56 | +2.8 |
| neg_len | 68.8 | 0.16 | 0.42 | +2.2 |
| verbal | 68.7 | 0.08 | 0.31 | +2.1 |
| lowest_group_conf | 68.6 | 0.19 | 0.44 | +2.0 |
| bottom10_conf | 68.5 | 0.21 | 0.47 | +1.9 |
| tail_conf | 68.3 | 0.21 | 0.42 | +1.6 |
| mean_conf | 68.2 | 0.23 | 0.45 | +1.6 |
| repo_ppl | 68.1 | 0.22 | 0.41 | +1.5 |
| mean_lp | 68.0 | 0.24 | 0.43 | +1.4 |

Break-even: wrong-answer masking rate t needed to match MAD (predicted) at a given correct-answer masking rate r:

| r | t to match MAD | t to beat MAD by 2 pp |
|---|---|---|
| 0.00 | 0.000 | 0.225 |
| 0.05 | 0.050 | 0.275 |
| 0.10 | 0.100 | 0.325 |
| 0.20 | 0.200 | 0.475 |
| 0.30 | 0.350 | 0.675 |
| 0.50 | 0.950 | nan |

