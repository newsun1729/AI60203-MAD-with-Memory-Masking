# Select-or-Debate v2: lenient MMLU-Pro labels + maths verifier (search on cal; exploratory)

## Within-question AUROC of the combiners (test split, lenient labels)

| Combiner | all | maths only |
|---|---|---|
| l_free | 0.750 | 0.835 |
| v2free | 0.803 | 0.921 |
| l_full | 0.824 | 0.932 |
| v2full | 0.827 | 0.950 |

MAD on cal (predicted): 65.7%, 7038 tok/q.

| Policy | thresholds | cal acc (pred.) | cal tok | test acc (pred.) | test tok | actions on test |
|---|---|---|---|---|---|---|
| SoD2-full-acc | t_stop=0.6, t_sel=0.7, t_keep=0.2, t_dis=None, resolve=True | 67.3 | 6859 | 71.6 | 6573 | debate 23%, resolve 13%, select 21%, stop 43% |
| SoD2-free-cheap | t_stop=0.6, t_sel=0.7, t_keep=0.3, t_dis=0.05, resolve=True | 66.3 | 4196 | 70.8 | 3993 | debate 20%, resolve 16%, select 19%, stop 45% |

New round-2 contexts to run: 257 (others reuse MAD or v1 runs).
