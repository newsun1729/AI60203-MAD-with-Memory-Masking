"""When does debate beat a vote? A condition from the measured surface (no new generation).

Take a question of difficulty p (the chance one first-round answer is right). First-round answers are independent draws,
so c, the number of right answers among the three agents, is Binomial(3, p), and n, the number right among eight, is
Binomial(8, p). Predictor C (madmm/e9.py, fitted on E8 data) gives the chance debate ends right after the agents see
c right and 3 - c wrong answers:
    D(c, p) = sum_k BetaBinomial(k; 3, pi(c, p), rho) * v_k
How the vote behaves is counted on E8 first rounds: w3[c] = P(vote of 3 right | c right), g8[n] = P(vote of 8 right | n
right). Then
    gain over the first vote of 3:  sum_c Bin(c; 3, p) (D(c, p) - w3[c])  =  rescue(p) - loss(p)
        rescue(p) = Bin(1) (D(1,p) - w3[1]) + Bin(0) (D(0,p) - w3[0])     questions debate fixes
        loss(p)   = Bin(2) (w3[2] - D(2,p)) + Bin(3) (w3[3] - D(3,p))     questions debate breaks
    gain over the vote of 8:        sum_c Bin(c; 3, p) D(c, p) - sum_n Bin(n; 8, p) g8[n]
With strongly agreeing agents (rho -> 1) D(c, p) -> pi(c, p), and for middling p the rule of thumb is
    (1 - p) (pi(1, p) - w3[1])  >  p (1 - pi(2, p)):
debate pays when an agent shown one right answer among wrong ones adopts it more often than an agent shown two right
answers abandons them. Against the vote of 8, what matters is g8: if wrong answers scatter (free-form maths) the vote
of 8 is already right with 2 or 3 right answers, so debate has little left to rescue; if wrong answers bunch on the
same option (multiple choice), the vote fails on hard questions and debate's rescue pays.

The gain over the vote of 3 is checked against measured debate minus first-round vote, binned by difficulty: on the E8
held-out questions (the data C was fitted on, so only a consistency check) and on the E9 questions (new data).

python -m madmm.debate_theory   -> results/theory/debate_gain.md, .json
"""
import functools
import json

import numpy as np
from scipy.stats import binom

from madmm import core
from madmm import e8
from madmm import e9

ROOT = core.ROOT
OUT = ROOT / "results/theory"
PS = np.linspace(0.02, 0.98, 49)
BINS = [(0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]


def vote_rates():
    """How the vote behaves, counted on all E8 first rounds (fit and held-out questions, three models):
    w3[c] = P(vote of the first 3 right | c of them right); g8[n] = P(vote of 8 right | n of 8 right)."""
    w3, g8 = {}, {}
    for d in e8.TASKS:
        h3, h8 = [[] for _ in range(4)], [[] for _ in range(9)]
        for m in e9.E8_MODELS:
            for q in e8.load_pool8(m).values():
                if q["d"] != d or len(q["S"]) != 8:
                    continue
                a = [s["ans"] for s in q["S"]]; c = int(sum(s["correct"] for s in q["S"][:3])); n = int(sum(s["correct"] for s in q["S"]))
                h3[c].append(core.grade(e8.vote(a[:3], d), q["gold"], d)); h8[n].append(core.grade(e8.vote(a, d), q["gold"], d))
        w3[d] = [float(np.mean(x)) if x else float(i >= 2) for i, x in enumerate(h3)]
        g8[d] = [float(np.mean(x)) if x else float(i >= 5) for i, x in enumerate(h8)]
    return w3, g8


def curves(pr, w3, g8, m, d):
    s = pr["surfaces"][f"{m}/{d}"]; rho = pr["rho"][d]; vk = pr["v_k"][d]
    res = []
    for p in PS:
        D = [e9.debate_C(e9.fC(s, c, 3 - c, p), rho, vk) for c in range(4)]
        B = binom.pmf(range(4), 3, p)
        rescue = B[1] * (D[1] - w3[d][1]) + B[0] * (D[0] - w3[d][0])
        loss = B[2] * (w3[d][2] - D[2]) + B[3] * (w3[d][3] - D[3])
        deb = float(B @ np.array(D)); sc8 = float(binom.pmf(range(9), 8, p) @ np.array(g8[d]))
        res.append({"p": float(p), "rescue": float(rescue), "loss": float(loss), "gain": float(rescue - loss),
                    "debate": deb, "vote3": float(B @ np.array(w3[d])), "sc8": sc8, "gain8": deb - sc8,
                    "pi1": e9.fC(s, 1, 2, p), "pi2": e9.fC(s, 2, 1, p)})
    return res


def crossings(cv, key="gain"):
    g = np.array([r[key] for r in cv]); p = np.array([r["p"] for r in cv])
    pos = p[g > 0]
    return (float(pos.min()), float(pos.max())) if len(pos) else None


def measured_bins(pairs):
    """pairs: [(p, debate right, first-round vote right)] -> per bin (n, mean gain in points)."""
    out = []
    for lo, hi in BINS:
        sel = [(a - b) for p, a, b in pairs if lo <= p < hi]
        out.append({"bin": f"{lo:.1f}-{min(hi, 1):.1f}", "n": len(sel), "gain": 100 * float(np.mean(sel)) if sel else None})
    return out


def predicted_bins(pr, w3, m, d, ps):
    out = []
    s = pr["surfaces"][f"{m}/{d}"]
    for lo, hi in BINS:
        sel = [p for p in ps if lo <= p < hi]
        g = []
        for p in sel:
            D = [e9.debate_C(e9.fC(s, c, 3 - c, p), pr["rho"][d], pr["v_k"][d]) for c in range(4)]
            g.append(float(binom.pmf(range(4), 3, p) @ (np.array(D) - np.array(w3[d]))))
        out.append(100 * float(np.mean(g)) if g else None)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    e8.load_pool8 = functools.lru_cache(None)(e8.load_pool8)  # loaded many times below; cache it
    pr = json.load(open(e9.E9 / "predictor.json")); w3, g8 = vote_rates()
    res = {"w3": w3, "g8": g8, "cells": {}}
    L = ["# When does debate beat a vote? Condition from the measured surface", "",
         "gain(p) = rescue(p) − loss(p): expected accuracy of debate minus the first-round vote of three, for a question where one "
         "first-round answer is right with probability p. From predictor C (fitted on E8 data). Points.", "",
         "The vote of 8 is modelled the same way: SC-8(p) = sum over n of Binomial(n; 8, p) g8(n), with g8(n) the rate at which "
         "the vote of 8 is right when n of the 8 answers are right (counted on E8 first rounds). How the vote behaves:", "",
         "| Task | vote of 3 right with c = 0, 1, 2, 3 right | vote of 8 right with n = 1, 2, 3, 4, 5 right |", "|---|---|---|"]
    L += [f"| {d} | " + ", ".join(f"{100*v:.0f}%" for v in w3[d]) + " | " + ", ".join(f"{100*v:.0f}%" for v in g8[d][1:6]) + " |" for d in e8.TASKS]
    L += ["", "| Cell | debate beats the first vote of 3 for p in | gain over vote of 3 at p = 0.3 / 0.5 / 0.7 | "
          "debate beats the vote of 8 for p in | gain over vote of 8 at p = 0.1 / 0.3 / 0.5 / 0.7 |", "|---|---|---|---|---|"]
    for m in e9.E8_MODELS:
        for d in e8.TASKS:
            cv = curves(pr, w3, g8, m, d); x = crossings(cv); x8 = crossings(cv, "gain8")
            at = lambda p, key="gain": 100 * min(cv, key=lambda r: abs(r["p"] - p))[key]  # noqa: E731
            rng = lambda x: "never" if x is None else f"{x[0]:.2f}–{x[1]:.2f}"  # noqa: E731
            res["cells"][f"{m}/{d}"] = {"curve": cv, "positive_range": x, "positive_range_sc8": x8}
            L.append(f"| {m}/{d} | {rng(x)} | {at(0.3):+.1f} / {at(0.5):+.1f} / {at(0.7):+.1f} | {rng(x8)} | "
                     + " / ".join(f"{at(p, 'gain8'):+.1f}" for p in (0.1, 0.3, 0.5, 0.7)) + " |")
    # check against measured debate minus first-round vote, binned by difficulty
    for label, src in (("E8 held-out (the data C was fitted on: a consistency check)", "e8"), ("E9 new questions (out of sample)", "e9")):
        rows = []
        for m in (e9.E8_MODELS if src == "e8" else e9.MODELS):
            for d in e8.TASKS:
                pairs = []
                if src == "e8":
                    P = e8.load_pool8(m)
                    D8 = e9.e8_debates(m)
                    pairs = [(D8[k]["p"], D8[k]["vote"], core.grade(e8.vote([s["ans"] for s in P[k]["S"][:3]], d), P[k]["gold"], d))
                             for k in D8 if D8[k]["d"] == d]
                else:
                    if not (e9.E9 / "out" / m).exists():
                        continue
                    M = e9.measured(m); P = e9.load_pool(m)
                    pairs = [(e8.difficulty(P[k]["S"]), M[k]["vote"], core.grade(e8.vote([s["ans"] for s in P[k]["S"][:3]], d), P[k]["gold"], d))
                             for k in M if k in P and P[k]["d"] == d]
                if not pairs:
                    continue
                mb = measured_bins(pairs); pb = predicted_bins(pr, w3, m, d, [p for p, _, _ in pairs])
                rows.append((f"{m}/{d}", mb, pb))
        if not rows:
            continue
        res[src + "_bins"] = {c: {"measured": mb, "predicted": pb} for c, mb, pb in rows}
        L += ["", f"## Check: measured vs predicted gain by difficulty, {label}", "",
              "Each cell: measured / predicted debate minus first-round vote, points (n questions).", "",
              "| Cell | " + " | ".join(f"p {b['bin']}" for b in rows[0][1]) + " |", "|---|" + "---|" * len(BINS)]
        for c, mb, pb in rows:
            L.append(f"| {c} | " + " | ".join("–" if b["gain"] is None else f"{b['gain']:+.0f} / {q:+.0f} ({b['n']})" for b, q in zip(mb, pb)) + " |")
        allm = [b["gain"] for _, mb, _ in rows for b in mb if b["gain"] is not None and b["n"] >= 10]
        allp = [q for _, mb, pb in rows for b, q in zip(mb, pb) if b["gain"] is not None and b["n"] >= 10]
        if len(allm) > 2:
            r = float(np.corrcoef(allm, allp)[0, 1]); sgn = int(np.sum(np.sign(allm) == np.sign(allp)))
            res[src + "_agreement"] = {"r": r, "sign_ok": sgn, "n_bins": len(allm)}
            L.append(f"\nBins with at least 10 questions: correlation of measured and predicted gain r = {r:.2f}; "
                     f"same sign in {sgn} of {len(allm)}.")
    json.dump(res, open(OUT / "debate_gain.json", "w"))
    open(OUT / "debate_gain.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
