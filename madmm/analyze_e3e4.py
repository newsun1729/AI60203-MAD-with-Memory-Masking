"""E3 response surface + E4 oracle masking.

python -m madmm.analyze_e3e4 <results_main_dir> <e3e4_glob> <e3_meta.json> <out_md>

E3 models (fitted by maximum likelihood on second-round samples; p_q = smoothed share correct in the 8-sample pool):
  plan     logit f = logit p_q + b_c c - b_e e + b_ce c e
  plan+b0  same plus a free intercept (second-round shift)
  A2.1     f = exp(-alpha e)                         (paper's Assumption 2.1; ignores c and p_q)
  A2.1*p   f = p_q exp(-alpha e)                     (charitable variant: the assumption on top of the base rate)
Held-out comparison: 5-fold cross-validation grouped by question; log loss and Brier score.
"""
import json
import sys
from collections import defaultdict

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from madmm import analysis as A
from madmm import core

EPS = 1e-6


def grade_text(text, d, gold):
    p = core.parse_response(text, d)
    return core.grade(p["answer"], gold, d), p["answer"]


def load_e3(glob_, meta, ibk, pool):
    rows = []
    for rec in A.iter_records(glob_):
        rid = rec["rid"]
        if not rid.startswith("e3|"):
            continue
        m = meta[rid]; k = m["key"]; d, it = ibk[k]
        S = pool[k]["samples"]
        nc = sum(s["correct"] == 1 for s in S)
        p = (nc + 0.5) / (len(S) + 1)
        for s in rec["samples"]:
            y, _ = grade_text(s["text"], d, it["answer"])
            rows.append({"set": m["set"], "c": m["c"], "e": m["e"], "key": k, "p": p, "y": y, "ds": d,
                         "agree": m["wrong_agree"]})
    return rows


def nll(f, y):
    f = np.clip(f, EPS, 1 - EPS)
    return -np.mean(y * np.log(f) + (1 - y) * np.log(1 - f))


def predict(name, th, c, e, p):
    if name == "plan":
        return expit(logit(p) + th[0] * c - th[1] * e + th[2] * c * e)
    if name == "plan+b0":
        return expit(th[3] + logit(p) + th[0] * c - th[1] * e + th[2] * c * e)
    if name == "plan+bp":
        return expit(th[3] + th[4] * logit(p) + th[0] * c - th[1] * e + th[2] * c * e)
    if name == "A2.1":
        return np.exp(-th[0] * e)
    if name == "A2.1*p":
        return p * np.exp(-th[0] * e)


NPAR = {"plan": 3, "plan+b0": 4, "plan+bp": 5, "A2.1": 1, "A2.1*p": 1}


def fit(name, c, e, p, y):
    x0 = np.zeros(NPAR[name]) + (0.1 if name.startswith("A2") else 0.0)
    bounds = [(0, 20)] if name.startswith("A2") else None
    r = minimize(lambda th: nll(predict(name, th, c, e, p), y), x0, method="L-BFGS-B" if bounds else "BFGS",
                 bounds=bounds)
    return r.x


def arr(rows):
    return (np.array([r["c"] for r in rows], float), np.array([r["e"] for r in rows], float),
            np.array([r["p"] for r in rows], float), np.array([r["y"] for r in rows], float))


def e3_section(rows, L):
    L += ["## E3. Response surface", "",
          "Accuracy of one second-round agent shown c correct and e wrong first-round answers (2 samples per cell). "
          "(0,0) = pool accuracy (no memories).", ""]
    for setname in ("contested", "wide"):
        R = [r for r in rows if r["set"] == setname]
        keys = sorted({r["key"] for r in R})
        base = np.mean([r["p"] for r in R if (r["c"], r["e"]) == (1, 0)]) if R else float("nan")
        L += [f"### {setname} set ({len(keys)} questions; mean pool accuracy {100*base:.1f}%)", "",
              "| c \\ e | 0 | 1 | 2 | 3 |", "|---|---|---|---|---|"]
        cells = defaultdict(list)
        for r in R:
            cells[(r["c"], r["e"])].append(r["y"])
        for c in range(4):
            row = [f"{100*base:.1f} (pool)" if (c, e) == (0, 0) else
                   (f"{100*np.mean(cells[(c, e)]):.1f}" if cells[(c, e)] else "–") for e in range(4)]
            L.append(f"| {c} | " + " | ".join(row) + " |")
        L.append("")
    R = [r for r in rows if r["set"] == "contested" and r["e"] >= 2]
    if R:
        ag = [r["y"] for r in R if r["agree"]]; dis = [r["y"] for r in R if not r["agree"]]
        L += [f"Contested cells with ≥2 wrong memories: accuracy {100*np.mean(ag):.1f}% when the wrong answers agree "
              f"(n={len(ag)}) vs {100*np.mean(dis):.1f}% when they differ (n={len(dis)}).", ""]

    # fits + grouped CV
    c, e, p, y = arr(rows)
    keys = np.array([r["key"] for r in rows])
    uk = np.array(sorted(set(keys)))
    rng = np.random.default_rng(0)
    fold_of = dict(zip(uk, rng.permutation(len(uk)) % 5))
    folds = np.array([fold_of[k] for k in keys])
    L += ["### Model comparison (5-fold CV grouped by question, all E3 samples)", "",
          "| Model | parameters (full-data fit) | held-out log loss | held-out Brier |", "|---|---|---|---|"]
    fits = {}
    for name in NPAR:
        th = fit(name, c, e, p, y); fits[name] = th
        pred = np.zeros_like(y)
        for f in range(5):
            tr, te = folds != f, folds == f
            thf = fit(name, c[tr], e[tr], p[tr], y[tr])
            pred[te] = predict(name, thf, c[te], e[te], p[te])
        if name.startswith("plan"):
            ps = f"b_c={th[0]:.2f}, b_e={th[1]:.2f}, b_ce={th[2]:.2f}" + (f", b0={th[3]:.2f}" if len(th) > 3 else "") + (f", b_p={th[4]:.2f}" if len(th) > 4 else "")
        else:
            ps = f"alpha={th[0]:.3f}"
        L.append(f"| {name} | {ps} | {nll(pred, y):.4f} | {np.mean((pred - y) ** 2):.4f} |")
    # cluster bootstrap on plan+b0
    B = []
    for _ in range(200):
        sk = rng.choice(uk, len(uk))
        idx = np.concatenate([np.where(keys == k)[0] for k in sk])
        B.append(fit("plan+b0", c[idx], e[idx], p[idx], y[idx]))
    B = np.array(B)
    lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
    L += ["", "plan+b0 coefficients with 95% cluster-bootstrap CIs (200 resamples by question): " +
          ", ".join(f"{n}={v:.2f} [{a:.2f}, {b:.2f}]" for n, v, a, b in zip(["b_c", "b_e", "b_ce", "b0"], fits["plan+b0"], lo, hi)), ""]
    # Assumption 2.1 at e=0: predicts 1.0
    z = [r["y"] for r in rows if r["e"] == 0]
    L += [f"At e=0 (only correct memories shown) Assumption 2.1 predicts accuracy 1.0; measured {100*np.mean(z):.1f}% "
          f"(n={len(z)}).", ""]
    return fits


def e4_section(main_dir, glob_, ibk, pool, L):
    def maj(rec, d, gold):
        if not rec or not rec.get("samples"):
            return 0.0
        smp = [{"answer": core.parse_response(s["text"], d)["answer"]} for s in rec["samples"]]
        return core.grade(A.vote_answer(smp, d), gold, d)

    recs = {}
    for pre in ("mad", "m2o", "m2s"):
        for r in A.iter_records(f"{main_dir}/{pre}/*.jsonl"):
            recs[r["rid"]] = r
    orc = {r["rid"].split("|", 1)[1]: r for r in A.iter_records(glob_) if r["rid"].startswith("oracle|")}
    res = defaultdict(lambda: defaultdict(list))
    agent = defaultdict(list)
    for k, r in orc.items():
        d, it = ibk[k]; gold = it["answer"]
        S = pool[k]["samples"]
        c3 = sum(s["correct"] == 1 for s in S[:3])
        grp = f"{c3}/3"
        vals = {"Vote-R1(3)": A.graded_vote(S[:3], d, gold), "SC-8": A.graded_vote(S, d, gold),
                "MAD": maj(recs.get(f"mad|{k}"), d, gold), "MAD-M2(O)": maj(recs.get(f"m2o|{k}"), d, gold),
                "MAD-M2(S)": maj(recs.get(f"m2s|{k}"), d, gold), "Oracle mask": maj(r, d, gold)}
        for m, v in vals.items():
            res[m][grp].append(v); res[m]["all"].append(v)
        agent["oracle"] += [grade_text(s["text"], d, gold)[0] for s in r["samples"]]
        if recs.get(f"mad|{k}"):
            agent["mad"] += [grade_text(s["text"], d, gold)[0] for s in recs[f"mad|{k}"]["samples"]]
    n = len(res["MAD"]["all"])
    L += ["## E4. Oracle masking (mixed first rounds only: 1 or 2 of 3 agents right)", "",
          f"n = {n} questions. Oracle mask keeps exactly the correct first-round answers. Accuracy % (majority of 3).", "",
          "| Method | 1/3 right | 2/3 right | all mixed | 95% CI |", "|---|---|---|---|---|"]
    for m in ["Vote-R1(3)", "SC-8", "MAD", "MAD-M2(O)", "MAD-M2(S)", "Oracle mask"]:
        _, lo, hi = A.bootstrap_ci(np.array(res[m]["all"]))
        L.append(f"| {m} | {100*np.mean(res[m]['1/3']):.1f} | {100*np.mean(res[m]['2/3']):.1f} | "
                 f"{100*np.mean(res[m]['all']):.1f} | [{100*lo:.1f}, {100*hi:.1f}] |")
    d_ = A.paired_diff(res["Oracle mask"]["all"], res["MAD"]["all"])
    L += ["", f"Oracle − MAD on mixed questions: {100*d_['diff']:+.1f} pp [{100*d_['lo']:+.1f}, {100*d_['hi']:+.1f}] "
          f"(McNemar p={d_['mcnemar_p']:.2g}). Agent-level accuracy: oracle {100*np.mean(agent['oracle']):.1f}%, "
          f"MAD {100*np.mean(agent['mad']):.1f}%.",
          f"Ceiling on the full core set (2,867 q): MAD + {100*d_['diff']*n/2867:.2f} pp if every mixed question got "
          f"the oracle mask and nothing else changed.", ""]


def main(main_dir, glob_, meta_p, out_md):
    meta = json.load(open(meta_p))
    ibk = A.items_by_key()
    pool = A.load_pool(f"{main_dir}/pool/*.jsonl", keep_text=False)
    rows = load_e3(glob_, meta, ibk, pool)
    L = ["# E3 / E4 (Qwen2.5-7B-Instruct-AWQ, Kaggle run madmm-e2-debate)", ""]
    e3_section(rows, L)
    e4_section(main_dir, glob_, ibk, pool, L)
    open(out_md, "w").write("\n".join(L) + "\n")
    json.dump(rows, open(out_md.replace(".md", "_e3rows.json"), "w"))
    print("\n".join(L))


if __name__ == "__main__":
    main(*sys.argv[1:5])
