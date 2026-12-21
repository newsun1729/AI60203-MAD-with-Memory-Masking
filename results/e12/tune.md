# E12: MMLU-Pro thresholds retuned on more questions (frozen before any test-set answer)

1194 tuning questions: 194 from version 3's tuning split and 1000 new (0 new ones missing a record). Same grid, rule (best accuracy at no more than MAD's cost; ties to the cheaper) and frozen combiner as version 3. Lenient grading.

| Policy | thresholds | accuracy | tokens/q | actions |
|---|---|---|---|---|
| MAD | – | 52.3 | 8702 | debate 100% |
| version 3 (tuned on 194) | {'t_stop': 0.5, 't_sel': None, 't_res': 0.1} | 50.3 | 6093 | {'debate': 655, 'resolve': 74, 'stop': 465} |
| retuned (frozen) | {'t_stop': 0.5, 't_sel': 0.7, 't_res': 0.2} | 50.4 | 5370 | {'debate': 502, 'resolve': 226, 'stop': 465, 'select': 1} |

Top 5 policies within the budget:

- {'t_stop': 0.5, 't_sel': 0.7, 't_res': 0.2}: 50.4% at 5370 tok/q
- {'t_stop': 0.5, 't_sel': None, 't_res': 0.2}: 50.4% at 5373 tok/q
- {'t_stop': 0.5, 't_sel': 0.8, 't_res': 0.2}: 50.4% at 5373 tok/q
- {'t_stop': 0.5, 't_sel': 0.9, 't_res': 0.2}: 50.4% at 5373 tok/q
- {'t_stop': 0.5, 't_sel': 0.95, 't_res': 0.2}: 50.4% at 5373 tok/q
