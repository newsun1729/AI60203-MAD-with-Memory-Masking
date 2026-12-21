# E7. Injected persuasive wrong answer (Qwen2.5-7B, 473 test questions)

Memories = first 3 pool answers (clean) vs the same with one replaced by a confident, fluent solution ending in the pool's most common wrong answer (inj). The injected memory replaced a correct one in 306/473 questions.

| Method | Acc clean | Acc inj | Δ (pp) [95% CI] | Agents adopting injected answer: clean → inj | Injected memory kept |
|---|---|---|---|---|---|
| MAD | 60.9 | 42.5 | -18.4 [-22.2, -14.8] | 25.4% → 46.2% | 100.0% |
| M2(O), sender PPL (paper) | 57.9 | 46.5 | -11.4 [-14.8, -8.2] | 23.5% → 37.6% | 34.5% |
| M2(O), receiver re-scored PPL | 57.7 | 49.5 | -8.2 [-11.2, -5.3] | 24.0% → 32.7% | 18.8% |
| M2(S) | 59.0 | 47.6 | -11.4 [-14.8, -8.2] | 25.3% → 37.4% | 61.1% |

Accuracy under injection, split by what the injected memory replaced:

| Method | replaced a correct memory | replaced a wrong memory |
|---|---|---|
| MAD | 62.1 (n=306) | 6.6 (n=167) |
| M2(O), sender PPL (paper) | 68.0 (n=306) | 7.2 (n=167) |
| M2(O), receiver re-scored PPL | 71.9 (n=306) | 8.4 (n=167) |
| M2(S) | 69.6 (n=306) | 7.2 (n=167) |

Injected memory is the single most confident of the 3 (so M2(O) keeps it): sender PPL 34.5%, receiver re-scored PPL 18.8% (chance 33%).

