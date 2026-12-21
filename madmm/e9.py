"""E9. A corrected debate model, tested on new questions (pre-registered: notes/preregistration_e9_e10.md).

E8's post hoc checks (results/e8/exploratory.md) found three reasons its debate predictions missed: the three round-2
agents mostly agree, so they are not independent voters; the per-agent surface was too steep in real debates; and the
official vote can be right when only one agent is. Predictor C changes exactly these three things and is fitted only
on E8 data (the fit-question grids and the E8 held-out debates):
  per-agent  pi = f_C(c, e, difficulty): the E8 surface form (plain, or with difficulty interactions, chosen by grouped
             cross-validation), fitted on the grid rows plus the per-agent rows of the real E8 debates, with an
             indicator for real-debate rows. Predictions use the real-debate setting.
  agreement  K, the number of right agents among 3, is beta-binomial with mean pi and intra-question correlation rho
             (per task, maximum likelihood on the E8 debates, pooled over Qwen-7B, Llama-8B and Phi-4-mini).
  the vote   v_k = P(official vote right | k right agents), per task, counted on the same E8 debates.
  P(debate right) = sum over k of P(K = k) * v_k.
Compared with B (the frozen E8 surface, majority of 3 independent agents, exactly as pre-registered for E8), B-agent
(the E8 post hoc fix: debate = per-agent accuracy from B) and "no change" (the first-round vote of 3).
New test: 200 questions per task never used in this project (MATH, MMLU-Pro, CommonsenseQA), for Qwen2.5-7B and
Llama-3.1-8B (the two E8 models that fit on the lab GPU): 8 first-round answers, then plain debate.

python -m madmm.e9 select | fit | predict | round2 <model> | eval
"""
import hashlib
import json
import sys
from collections import defaultdict

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import betaln, comb

from madmm import analysis as A
from madmm import core
from madmm import e8
from madmm import e8_explore as EX
from madmm.mmlu_lenient import fix

ROOT = core.ROOT
E9 = ROOT / "results/e9"
JOBS = E9 / "jobs"
TASKS = e8.TASKS
MCQ = e8.MCQ
MODELS = ["qwen7", "llama8"]
E8_MODELS = ["qwen7", "llama8", "phi4"]
N = 200
SEED = 2711


# ---------------------------------------------------------------- questions and first-round answers
def items():
    return json.load(open(E9 / "items.json"))


def select():
    used = {core.qkey(d, it) for d, it in core.core_set()}
    used |= {f"{d}:{i}" for d, i in json.load(open(ROOT / "results/fresh/questions.json"))}
    used |= set(e8.items())
    rng = np.random.RandomState(SEED); out = {}
    for d in TASKS:
        data = {core.qkey(d, it): it for it in core.load_dataset(d)}
        free = sorted(k for k in data if k not in used)
        for k in sorted(str(x) for x in rng.choice(free, N, replace=False)):
            out[k] = {"d": d, "query": data[k]["query"], "answer": data[k]["answer"]}
    JOBS.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(E9 / "items.json", "w"))
    e8.write_jobs(JOBS / "pool.jsonl", [{"rid": f"pool|{k}", "prompt": core.cot_prompt(it["query"]), "n": 8, "max_tokens": 4096}
                                        for k, it in sorted(out.items())])


def load_pool(model):
    its = items(); P = {}
    for rec in A.iter_records(str(E9 / "out" / model / "pool*.jsonl")):
        k = rec["rid"].split("|", 1)[1]
        if k not in its or k in P:
            continue
        it = its[k]; d = it["d"]; S = []
        for s in rec["samples"]:
            pr = core.parse_response(s["text"], d)
            ans = fix(pr["answer"], s["text"], it["query"])[0] if d in MCQ else pr["answer"]
            S.append({"think": pr["think"], "raw": pr["answer"], "ans": ans, "correct": core.grade(ans, it["answer"], d),
                      "tok": rec["n_in"] + s["n_out"], "finish": s.get("finish")})
        P[k] = {"d": d, "query": it["query"], "gold": it["answer"], "S": S}
    return P


# ---------------------------------------------------------------- predictor C, fitted on E8 data only
def e8_debates(model):
    """E8 held-out debates of one model: c, difficulty, the three graded round-2 answers, the graded official vote."""
    its = e8.items(); P = e8.load_pool8(model); per = EX.per_agent(model, its); M = e8.measured(model, its).get("mad", {})
    out = {}
    for k, q in P.items():
        if q["role"] != "held" or k not in M or len(per.get(k, [])) != 3:
            continue
        S = q["S"]
        out[k] = {"d": q["d"], "c": int(sum(s["correct"] for s in S[:3])), "p": e8.difficulty(S), "y": per[k], "vote": M[k]}
    return out


def featsC(c, e, p, real, v):
    X = e8.feats(c, e, p, v)
    return np.column_stack([X, np.broadcast_to(np.asarray(real, float), (len(X),))])


def fitC(rows, v):
    from sklearn.linear_model import LogisticRegression
    c, e, p, y, real = (np.array([r[x] for r in rows], float) for x in ("c", "e", "p", "y", "real"))
    m = LogisticRegression(C=1e4, max_iter=10000).fit(featsC(c, e, p, real, v), y)
    return {"v": v, "coef": m.coef_[0].tolist(), "b": float(m.intercept_[0])}


def fC(s, c, e, p, real=1.0):
    z = s["b"] + featsC([c], [e], [p], real, s["v"]) @ np.array(s["coef"])
    return float(1 / (1 + np.exp(-z[0])))


def cvC(rows, v, k=5):
    keys = sorted({r["key"] for r in rows}); fold = dict(zip(keys, np.random.default_rng(0).permutation(len(keys)) % k))
    ll = 0.0
    for f in range(k):
        tr = [r for r in rows if fold[r["key"]] != f]; te = [r for r in rows if fold[r["key"]] == f]
        s = fitC(tr, v)
        for r in te:
            pr = min(max(fC(s, r["c"], r["e"], r["p"], r["real"]), 1e-6), 1 - 1e-6)
            ll -= r["y"] * np.log(pr) + (1 - r["y"]) * np.log(1 - pr)
    return ll / len(rows)


def bb_pmf(pi, rho, n=3):
    pi = min(max(pi, 1e-6), 1 - 1e-6)
    a = pi * (1 - rho) / rho; b = (1 - pi) * (1 - rho) / rho
    return np.array([comb(n, k) * np.exp(betaln(k + a, n - k + b) - betaln(a, b)) for k in range(n + 1)])


def debate_C(pi, rho, vk):
    return float(bb_pmf(pi, rho) @ np.array(vk))


def fit():
    """Fit predictor C on E8 data and freeze it in results/e9/predictor.json (before any E9 answer exists)."""
    E9.mkdir(parents=True, exist_ok=True)
    surf, deb = {}, {}
    for m in E8_MODELS:
        P = e8.load_pool8(m); grid = e8.grid_rows(m, P); D = e8_debates(m); deb[m] = D
        for d in TASKS:
            rows = [dict(r, real=0.0) for r in grid if r["d"] == d]
            for k, q in D.items():
                if q["d"] == d:
                    rows += [{"d": d, "c": q["c"], "e": 3 - q["c"], "p": q["p"], "y": y, "key": k, "real": 1.0} for y in q["y"]]
            ll = {v: cvC(rows, v) for v in (0, 2)}; v = min(ll, key=ll.get)
            s = fitC(rows, v); s["cv"] = ll; s["n_rows"] = len(rows); s["n_real_q"] = sum(q["d"] == d for q in D.values())
            surf[f"{m}/{d}"] = s
    rho, vk = {}, {}
    for d in TASKS:
        obs = [(fC(surf[f"{m}/{d}"], q["c"], 3 - q["c"], q["p"]), int(sum(q["y"])), q["vote"])
               for m in E8_MODELS for q in deb[m].values() if q["d"] == d]
        nll = lambda r: -sum(np.log(max(bb_pmf(pi, r)[K], 1e-12)) for pi, K, _ in obs)  # noqa: E731
        rho[d] = float(minimize_scalar(nll, bounds=(1e-3, 0.99), method="bounded").x)
        vk[d] = [float(np.mean([v for _, K, v in obs if K == k])) if any(K == k for _, K, _ in obs) else float(k >= 2)
                 for k in range(4)]
        vk[d + "_n"] = [sum(K == k for _, K, _ in obs) for k in range(4)]
    # in-sample check on the E8 cells (not a test: these are the data C was fitted on)
    insample = {}
    preds8 = json.load(open(ROOT / "results/e8/predictions.json"))["cells"]
    for m in E8_MODELS:
        for d in TASKS:
            qs = [q for q in deb[m].values() if q["d"] == d]
            sB = preds8[f"{m}/{d}"]["surface_B"]
            insample[f"{m}/{d}"] = {"n": len(qs), "measured": float(np.mean([q["vote"] for q in qs])),
                                    "C": float(np.mean([debate_C(fC(surf[f"{m}/{d}"], q["c"], 3 - q["c"], q["p"]), rho[d], vk[d]) for q in qs])),
                                    "B": float(np.mean([e8.maj3(e8.f_of(sB, q["c"], 3 - q["c"], q["p"])) for q in qs]))}
    out = {"surfaces": surf, "rho": rho, "v_k": vk, "insample_e8": insample,
           "B_surfaces": {f"{m}/{d}": preds8[f"{m}/{d}"]["surface_B"] for m in MODELS for d in TASKS}}
    json.dump(out, open(E9 / "predictor.json", "w"), indent=1)
    print(json.dumps({"rho": rho, "v_k": vk}, indent=1))
    for c, r in insample.items():
        print(f"{c}: n={r['n']} measured {100*r['measured']:.1f}  C {100*r['C']:.1f}  B {100*r['B']:.1f}  (in-sample)")
    print("C mean |miss| in-sample:", 100 * np.mean([abs(r["measured"] - r["C"]) for r in insample.values()]),
          " B:", 100 * np.mean([abs(r["measured"] - r["B"]) for r in insample.values()]))


# ---------------------------------------------------------------- predictions (written before any E9 debate)
def predict():
    its = items(); pr = json.load(open(E9 / "predictor.json"))
    cells = {}
    for m in MODELS:
        P = load_pool(m)
        for d in TASKS:
            per_q = {}
            for k in sorted(k for k, it in its.items() if it["d"] == d):
                if k not in P or len(P[k]["S"]) != 8:
                    continue
                q = P[k]; S = q["S"]; c = int(sum(s["correct"] for s in S[:3])); p = e8.difficulty(S)
                pi = fC(pr["surfaces"][f"{m}/{d}"], c, 3 - c, p); fb = e8.f_of(pr["B_surfaces"][f"{m}/{d}"], c, 3 - c, p)
                per_q[k] = {"c": c, "p": p, "pi": pi, "C": debate_C(pi, pr["rho"][d], pr["v_k"][d]), "B": e8.maj3(fb), "B_agent": fb,
                            **e8.round1_baselines(q)}
            mean = lambda key: float(np.mean([v[key] for v in per_q.values()]))  # noqa: E731
            cells[f"{m}/{d}"] = {"model": m, "task": d, "n": len(per_q), **{x: mean(x) for x in ("C", "B", "B_agent", "Vote-R1(3)", "SC-8", "CoT")},
                                 "router_C": "debate" if mean("C") > mean("SC-8") else "vote", "per_q": per_q}
    sha = hashlib.sha256(open(E9 / "predictor.json", "rb").read()).hexdigest()[:16]
    json.dump({"predictor_sha256_16": sha, "cells": cells}, open(E9 / "predictions.json", "w"))
    L = ["# E9 predictions, written before any E9 debate was run", "",
         f"Predictor C frozen in results/e9/predictor.json (SHA-256 {sha}). Accuracy %, lenient grading for multiple choice.", "",
         "| Cell | n | CoT | vote of 3 (no change) | SC-8 | pred. debate, C | pred. debate, B (E8) | B per agent | router (C vs SC-8) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for n, c in cells.items():
        L.append(f"| {n} | {c['n']} | {100*c['CoT']:.1f} | {100*c['Vote-R1(3)']:.1f} | {100*c['SC-8']:.1f} | {100*c['C']:.1f} | "
                 f"{100*c['B']:.1f} | {100*c['B_agent']:.1f} | {c['router_C']} |")
    open(E9 / "predictions.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def round2(model):
    P = load_pool(model)
    jobs = [{"rid": f"mad|{k}", "prompt": core.debate_prompt(q["query"], [e8.mem(q["S"][i]) for i in range(3)]), "n": 3, "max_tokens": 4096}
            for k, q in sorted(P.items()) if len(q["S"]) == 8]
    e8.write_jobs(JOBS / f"{model}_round2.jsonl", jobs)


# ---------------------------------------------------------------- evaluation (fixed before any E9 debate)
def measured(model):
    its = items(); out = {}
    for rec in A.iter_records(str(E9 / "out" / model / "round2*.jsonl")):
        k = rec["rid"].split("|", 1)[1]
        if k in its and k not in out:
            it = its[k]; a = e8.answers_of(rec, it["d"], it["query"])
            if a:
                out[k] = {"vote": core.grade(e8.vote(a, it["d"]), it["answer"], it["d"]),
                          "agents": [core.grade(x, it["answer"], it["d"]) for x in a]}
    return out


def evaluate():
    pred = json.load(open(E9 / "predictions.json"))["cells"]
    meas = {m: measured(m) for m in MODELS}
    rows = []
    for n, c in pred.items():
        M = meas[c["model"]]; ks = sorted(k for k in c["per_q"] if k in M)
        if not ks:
            continue
        pq = c["per_q"]; y = np.array([M[k]["vote"] for k in ks], float)
        r = {"cell": n, "model": c["model"], "task": c["task"], "n": len(ks), "missing": len(c["per_q"]) - len(ks), "y": y,
             "per_agent": float(np.mean([np.mean(M[k]["agents"]) for k in ks]))}
        for x in ("C", "B", "B_agent", "Vote-R1(3)", "SC-8"):
            r[x + "_q"] = np.array([pq[k][x] for k in ks], float)
        r["MAD"] = y.mean(); r["SC-8"] = r["SC-8_q"].mean()
        rows.append(r)
    P = ("C", "B", "B_agent", "Vote-R1(3)")
    lab = {"C": "C: corrected model", "B": "B: E8 surface, majority of 3", "B_agent": "B per agent (E8 post hoc)",
           "Vote-R1(3)": "no change: first-round vote of 3"}
    brier = lambda x, rs, idx=None: np.mean(np.concatenate([((r[x + "_q"] - r["y"]) ** 2)[idx[j]] if idx else (r[x + "_q"] - r["y"]) ** 2  # noqa: E731
                                                            for j, r in enumerate(rs)]))
    mae = lambda x, rs, idx=None: np.mean([abs((r["y"][idx[j]].mean() - r[x + "_q"][idx[j]].mean()) if idx else (r["MAD"] - r[x + "_q"].mean()))  # noqa: E731
                                           for j, r in enumerate(rs)])
    rng = np.random.default_rng(1); bb, bm = defaultdict(list), defaultdict(list)
    for _ in range(2000):
        idx = [rng.integers(0, r["n"], r["n"]) for r in rows]
        b0, m0 = brier("C", rows, idx), mae("C", rows, idx)
        for x in P[1:]:
            bb[x].append(brier(x, rows, idx) - b0); bm[x].append(mae(x, rows, idx) - m0)
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    L = ["# E9 results: corrected debate model on new questions (pre-registered)", "",
         "| Cell | n | measured debate | per-agent | pred. C | pred. B | B per agent | vote of 3 | SC-8 | debate − SC-8 measured | C − SC-8 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        dd = e8.paired_boot(r["y"], r["SC-8_q"])
        r["MAD_minus_SC8"] = dd
        L.append(f"| {r['cell']} | {r['n']} | {100*r['MAD']:.1f} | {100*r['per_agent']:.1f} | {100*r['C_q'].mean():.1f} | {100*r['B_q'].mean():.1f} | "
                 f"{100*r['B_agent_q'].mean():.1f} | {100*r['Vote-R1(3)_q'].mean():.1f} | {100*r['SC-8']:.1f} | "
                 f"{100*dd[0]:+.1f} [{100*dd[1]:+.1f}, {100*dd[2]:+.1f}] | {100*(r['C_q'].mean()-r['SC-8']):+.1f} |")
    summ = {"n_questions": int(sum(r["n"] for r in rows)), "missing": int(sum(r["missing"] for r in rows)), "cells": len(rows)}
    L += ["", f"## H1 (primary): per-question Brier score over all {summ['n_questions']} questions", "",
          "| Predictor | Brier | its Brier minus C's [95% CI] |", "|---|---|---|"]
    summ["brier"] = {}
    for x in P:
        d0 = brier(x, rows) - brier("C", rows)  # point estimate; the interval is the bootstrap percentile interval
        e = "–" if x == "C" else f"{d0:+.4f} [{ci(bb[x])[0]:+.4f}, {ci(bb[x])[1]:+.4f}]"
        L.append(f"| {lab[x]} | {brier(x, rows):.4f} | {e} |")
        summ["brier"][x] = {"brier": float(brier(x, rows))} | ({} if x == "C" else {"minus_C": float(d0), "ci": ci(bb[x])})
    L += ["", f"## H2 and H3: mean absolute error of predicted debate accuracy over the {len(rows)} cells", "",
          "| Predictor | MAE (points) | its MAE minus C's [95% CI] |", "|---|---|---|"]
    summ["mae"] = {}
    for x in P:
        d0 = mae(x, rows) - mae("C", rows)
        e = "–" if x == "C" else f"{100*d0:+.1f} [{100*ci(bm[x])[0]:+.1f}, {100*ci(bm[x])[1]:+.1f}]"
        L.append(f"| {lab[x]} | {100*mae(x, rows):.1f} | {e} |")
        summ["mae"][x] = {"mae": float(mae(x, rows))} | ({} if x == "C" else {"minus_C": float(d0), "ci": ci(bm[x])})
    gp = np.array([r["C_q"].mean() - r["SC-8"] for r in rows]); gm = np.array([r["MAD"] - r["SC-8"] for r in rows])
    rr = float(np.corrcoef(gp, gm)[0, 1]) if len(rows) > 2 else float("nan")
    router = np.mean([r["MAD"] if r["C_q"].mean() > r["SC-8"] else r["SC-8"] for r in rows])
    summ["H4"] = {"r": rr, "sign_ok": int(np.sum(np.sign(gp) == np.sign(gm))), "n": len(rows), "router": float(router),
                  "always_debate": float(np.mean([r["MAD"] for r in rows])), "always_vote": float(np.mean([r["SC-8"] for r in rows]))}
    L += ["", "## H4: does C tell when debate beats the vote of 8?", "",
          f"- Pearson r between predicted and measured (debate − SC-8) over {len(rows)} cells: {rr:.2f}",
          f"- Sign agreement: {summ['H4']['sign_ok']} of {len(rows)}",
          f"- Router (debate where C predicts debate > SC-8, else vote): {100*router:.1f}%; always debate "
          f"{100*summ['H4']['always_debate']:.1f}%; always vote {100*summ['H4']['always_vote']:.1f}%"]
    json.dump(summ, open(E9 / "summary.json", "w"), indent=1, default=float)
    json.dump([{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()} for r in rows],
              open(E9 / "results.json", "w"), default=float)
    open(E9 / "results.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "round2":
        round2(sys.argv[2])
    else:
        {"select": select, "fit": fit, "predict": predict, "eval": evaluate}[cmd]()
