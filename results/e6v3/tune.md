# Select-or-Debate v3: per-type thresholds tuned on real cal outcomes (frozen before fresh data)

Combiner: v2 'free + verifier', lenient labels. Feature pipeline check: max |recomputed − stored| test score = 0.00e+00.

## maths: 373 cal questions; MAD 75.1% at 6055 tok/q; cheapest policy 3647 tok/q

| Policy | thresholds | cal acc | cal tok/q | actions on cal |
|---|---|---|---|---|
| SoD3-acc | {'t_stop': None, 't_sel': 0.7, 't_res': None} | 76.7 | 4861 | {'select': 275, 'debate': 98} |

## mmlu: 194 cal questions; MAD 47.4% at 8837 tok/q; cheapest policy 4476 tok/q

| Policy | thresholds | cal acc | cal tok/q | actions on cal |
|---|---|---|---|---|
| SoD3-acc | {'t_stop': 0.5, 't_sel': None, 't_res': 0.1} | 47.4 | 6023 | {'debate': 102, 'stop': 80, 'resolve': 12} |

