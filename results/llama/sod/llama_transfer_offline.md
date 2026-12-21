# Llama-3.1-8B transfer of Select-or-Debate (free combiner and thresholds frozen from Qwen)

499 questions (499 in the test split). Agents = pool samples 0-2.

## Detector transfer (first-round answers)

| Score | pooled AUROC (all) | within-question AUROC (all) | pooled AUROC (test) | within-q AUROC (test) |
|---|---|---|---|---|
| Qwen combiner, frozen, raw features | 0.696 | 0.632 | 0.696 | 0.632 |
| Qwen combiner, frozen, quantile-mapped features | 0.897 | 0.734 | 0.897 | 0.734 |
| Llama-refit combiner (5-fold cross-fit) | 0.906 | 0.776 | 0.906 | 0.776 |
| agreement among 3 | 0.865 | 0.734 | 0.865 | 0.734 |
| mean_conf | 0.681 | 0.639 | 0.681 | 0.639 |
| repo_ppl | 0.789 | 0.663 | 0.789 | 0.663 |
| mean_lp | 0.790 | 0.666 | 0.790 | 0.666 |

Calibration of the frozen combiner on Llama, raw: mean score 0.411 vs accuracy 0.460; accuracy by score bin [0.0,0.3): 0.21 (n=704), [0.3,0.6): 0.70 (n=211), [0.6,0.8): 0.89 (n=309), [0.8,1.0): 0.42 (n=273)  
Calibration of the frozen combiner on Llama, quantile-mapped: mean score 0.443 vs accuracy 0.460; accuracy by score bin [0.0,0.3): 0.14 (n=740), [0.3,0.6): 0.44 (n=185), [0.6,0.8): 0.74 (n=153), [0.8,1.0): 0.94 (n=419)  

Policies below use the quantile-mapped scores (the transfer method, fixed before any policy result).

SoD-free-cheap {'t_stop': 0.8, 't_sel': None, 't_keep': 0.3, 't_dis': 0.05, 'resolve': True, 'score': 'free'}: actions debate 40%, resolve 32%, stop 27%
SoD-free-acc {'t_stop': None, 't_sel': 0.95, 't_keep': 0.1, 't_dis': None, 'resolve': False, 'score': 'free'}: actions debate 87%, select 13%

New round-2 contexts needed: 278
