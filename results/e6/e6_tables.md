# E6. Select-or-Debate: offline policy search (cal split, fitted E3 surface)

Surface plan+bp, theta=[2.349, 0.213, -0.731, -0.06, 0.599]. Accuracy = predicted majority-of-3 for debates; stop/select/resolve use the real pool answers. Tokens = estimated input+output per question.

## Baselines as points of the policy space (predicted)

| Policy | cal acc | cal tok/q | test acc | test tok/q |
|---|---|---|---|---|
| MAD | 63.3 | 7038 | 66.6 | 6686 |
| M2(S) | 64.4 | 9225 | 68.1 | 8866 |
| M2(O) | 63.4 | 4917 | 66.1 | 4702 |

MAD on cal: predicted 63.3%, 7038 tok/q.

## Chosen on cal (budget = share of MAD tokens), evaluated on test (predicted)

| Policy | thresholds | cal acc | cal tok | test acc | test tok | Δ vs MAD (test, pp) | actions on test |
|---|---|---|---|---|---|---|---|
| SoD-free-acc | t_stop=None, t_sel=0.95, t_keep=0.1, t_dis=None, resolve=False | 63.7 | 6412 | 66.1 | 6084 | -0.5 | debate 91%, select 9% |
| SoD-free-cheap | t_stop=0.8, t_sel=None, t_keep=0.3, t_dis=0.05, resolve=True | 62.9 | 4188 | 66.4 | 4011 | -0.2 | debate 44%, resolve 20%, stop 35% |
| SoD-full-acc | t_stop=0.6, t_sel=0.7, t_keep=0.1, t_dis=None, resolve=False | 65.0 | 7020 | 68.3 | 6652 | +1.7 | debate 39%, select 19%, stop 41% |

## Ablations of SoD-full-acc (predicted, test)

| Variant | test acc | test tok |
|---|---|---|
| no stop rule | 68.3 | 6804 |
| no select | 67.9 | 7217 |
| no dissent rule | 68.3 | 6652 |
| no resolve (debate all-wrong) | 68.3 | 6652 |
| free combiner | 65.3 | 4159 |
| hard mask only (no stop/select) | 68.2 | 8857 |
