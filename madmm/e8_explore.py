"""E8 exploratory analysis, written AFTER the pre-registered results were scored (labelled post hoc everywhere).

1. Residual of predicted debate accuracy by c, the number of right answers among the three first-round answers.
2. Per-agent round-2 accuracy (before the majority vote), measured vs predicted, to separate two error sources:
   the per-agent surface itself, and the majority step that assumes the three agents are independent.
3. MAE over the blind cells if the majority step is dropped (debate accuracy = mean per-agent accuracy).
4. How often debate's vote is right with only one right agent (the two wrong agents disagree), which the
   pre-registered "at least 2 of 3 right" formula counts as wrong.
The measured target is the official debate result (graded vote of the three round-2 answers), as in the evaluation.

usage: python -m madmm.e8_explore  -> results/e8/exploratory.md
"""
import json

import numpy as np

from madmm import analysis as A
from madmm import core
from madmm import e8 as e

MODELS = ["qwen7", "llama8", "phi4", "qwen32"]


def per_agent(model, its):
    out = {}
    globs = [str(e.E8 / "out" / model / "round2*.jsonl")] + ([str(e.ROOT / "results/fresh/out/mad.jsonl")] if model == "qwen7" else [])
    for g in globs:
        for r in A.iter_records(g):
            kind, k = r["rid"].split("|", 1)
            if kind != "mad" or k not in its or k in out:
                continue
            it = its[k]
            out[k] = [core.grade(a, it["answer"], it["d"]) for a in e.answers_of(r, it["d"], it["query"])]
    return out


def main():
    its = e.items(); preds = json.load(open(e.E8 / "predictions.json"))
    L = ["# E8 exploratory analysis (post hoc: after the pre-registered results were scored)", "",
         "c = right answers among the three first-round answers shown to the round-2 agents. Accuracy %.", "",
         "## Per-agent accuracy in round 2 vs debate (majority of 3), by c", "",
         "| Cell | c | n | per-agent measured | per-agent predicted (B) | debate measured (official vote) | debate predicted (B, majority of 3 independent agents) | vote of 8 |",
         "|---|---|---|---|---|---|---|---|"]
    mae = {"B_majority": [], "B_per_agent": [], "A_per_agent": [], "no_change": []}
    one_right = []
    for m in MODELS:
        per = per_agent(m, its); M = e.measured(m, its)["mad"]
        for d in e.TASKS:
            cell = preds["cells"][f"{m}/{d}"]; pq = cell["per_q"]
            ks_all = [k for k in pq if k in per and per[k] and k in M]
            for c in range(4):
                ks = [k for k in ks_all if pq[k]["c"] == c]
                if not ks:
                    continue
                fm = np.mean([np.mean(per[k]) for k in ks])
                fp = np.mean([e.f_of(cell["surface_B"], c, 3 - c, pq[k]["p"]) for k in ks])
                dm = np.mean([M[k] for k in ks]); dp = np.mean([pq[k]["B"] for k in ks])
                sc = np.mean([pq[k]["SC-8"] for k in ks])
                L.append(f"| {m}/{d} | {c} | {len(ks)} | {100*fm:.0f} | {100*fp:.0f} | {100*dm:.0f} | {100*dp:.0f} | {100*sc:.0f} |")
            if cell["blind"]:
                meas = np.mean([M[k] for k in ks_all])
                one_right.append((f"{m}/{d}", 100 * np.mean([float(sum(per[k]) == 1 and M[k] == 1) for k in ks_all]),
                                  100 * np.mean([float(sum(per[k]) >= 2) for k in ks_all]), 100 * meas))
                mae["B_majority"].append(abs(meas - np.mean([pq[k]["B"] for k in ks_all])))
                mae["B_per_agent"].append(abs(meas - np.mean([e.f_of(cell["surface_B"], pq[k]["c"], 3 - pq[k]["c"], pq[k]["p"]) for k in ks_all])))
                mae["A_per_agent"].append(abs(meas - np.mean([e.f_of(cell["surface_A"], pq[k]["c"], 3 - pq[k]["c"], pq[k]["p"]) for k in ks_all])))
                mae["no_change"].append(abs(meas - np.mean([pq[k]["Vote-R1(3)"] for k in ks_all])))
    L += ["", f"## Mean absolute error of predicted debate accuracy over the {len(mae['B_majority'])} blind cells", "",
          "| Predictor | MAE (points) |", "|---|---|"]
    for k, n in [("B_majority", "B, majority of 3 independent agents (pre-registered)"),
                 ("B_per_agent", "B, no majority step: debate = mean per-agent accuracy (post hoc)"),
                 ("A_per_agent", "A, no majority step (post hoc)"), ("no_change", "no change: debate = first-round vote of 3")]:
        L.append(f"| {n} | {100*np.mean(mae[k]):.1f} |")
    L += ["", "## Debate right with only one right agent (blind cells)", "",
          "| Cell | debate measured | at least 2 of 3 agents right | points from questions with exactly one right agent |", "|---|---|---|---|"]
    for c, a, b, t in one_right:
        L.append(f"| {c} | {t:.1f} | {b:.1f} | {a:.1f} |")
    open(e.E8 / "exploratory.md", "w").write("\n".join(L) + "\n")
    json.dump({k: float(np.mean(v)) for k, v in mae.items()}, open(e.E8 / "exploratory.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
