"""E8. When is debate worth it? Response surfaces across models and tasks, and a pre-registered prediction test.

For each (model, task) cell:
  fit   150 questions: 8 first-round answers, then a grid: an agent is shown c right and e wrong answers taken
        from its own answers to that question (every (c, e) with c + e = 1..3 the question's answers allow), n = 2.
        A logistic response surface f(c, e, difficulty) is fitted on these rows only.
  held  200 different questions: 8 first-round answers. From these alone (no debate run yet) the surface predicts
        MAD and MAD-M2(O) accuracy. The predictions are committed (notes/preregistration_e8.md); then MAD, M2(O) and a
        mixed-model debate (qwen7 + llama8 + phi4) are run and compared with them.
Two surfaces per cell:
  A  "E3 design": only the cells the original E3 grid used (contested questions: all 9 cells; other questions:
     (1,0), (0,1), (1,1)); plain logistic in logit(difficulty), c, e, c*e.
  B  "full design": all grid rows; the same model, or one with difficulty interactions (c*logit p, e*logit p),
     whichever has the lower grouped 5-fold cross-validated log loss on the fit rows.
Models: qwen7 = Qwen2.5-7B-Instruct AWQ, llama8 = Llama-3.1-8B-Instruct AWQ, phi4 = Phi-4-mini-instruct (fp16),
        qwen32 = Qwen2.5-32B-Instruct AWQ. Tasks: MATH, MMLU-Pro, CommonsenseQA (dev split).
Multiple-choice answers (MMLU-Pro, CSQA) are graded leniently (option text mapped to its letter) everywhere.

python -m madmm.e8 select | pertask | grid <model> | predict | round2 <model> | het | eval
"""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.special import logit

from madmm import analysis as A
from madmm import analyze_e3e4 as AE
from madmm import core
from madmm.build_round2 import objective_mask
from madmm.mmlu_lenient import fix

ROOT = core.ROOT
E8 = ROOT / "results/e8"
JOBS = E8 / "jobs"
TASKS = ["math", "mmlu_pro", "csqa"]
MCQ = {"mmlu_pro", "csqa"}
N_FIT, N_HELD = 150, 200
SEED = 2612
MODELS = {"qwen7": "Qwen/Qwen2.5-7B-Instruct-AWQ", "llama8": "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4",
          "phi4": "microsoft/Phi-4-mini-instruct", "qwen32": "Qwen/Qwen2.5-32B-Instruct-AWQ"}
HET = ["qwen7", "llama8", "phi4"]
CONTESTED = [(1, 0), (2, 0), (3, 0), (0, 1), (0, 2), (0, 3), (1, 1), (2, 1), (1, 2)]
E3_WIDE = {(1, 0), (0, 1), (1, 1)}


# ---------------------------------------------------------------- data
def items():
    return json.load(open(E8 / "items.json"))


def select():
    E8.mkdir(parents=True, exist_ok=True); JOBS.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(SEED)
    used = {core.qkey(d, it) for d, it in core.core_set()}
    fresh = json.load(open(ROOT / "results/fresh/questions.json"))
    fresh_keys = {d: sorted(f"{dd}:{i}" for dd, i in fresh if dd == d) for d in ("math", "mmlu_pro")}
    out = {}
    for d in TASKS:
        data = {core.qkey(d, it): it for it in core.load_dataset(d)}
        if d in fresh_keys:  # held-out = subset of the fresh questions (Qwen-7B already has answers and MAD there)
            held = sorted(str(x) for x in rng.choice(fresh_keys[d], N_HELD, replace=False))
            rest = sorted(k for k in data if k not in used and k not in set(fresh_keys[d]))
            fit = sorted(str(x) for x in rng.choice(rest, N_FIT, replace=False))
        else:
            allk = sorted(data)
            pick = rng.choice(len(allk), N_HELD + N_FIT, replace=False)
            held = sorted(allk[i] for i in pick[:N_HELD]); fit = sorted(allk[i] for i in pick[N_HELD:])
        for role, ks in (("held", held), ("fit", fit)):
            for k in ks:
                out[k] = {"d": d, "role": role, "query": data[k]["query"], "answer": data[k]["answer"]}
    json.dump(out, open(E8 / "items.json", "w"))
    qwen_have = set(fresh_keys["math"]) | set(fresh_keys["mmlu_pro"])
    n_all = n_q = 0
    with open(JOBS / "pool_all.jsonl", "w") as fa, open(JOBS / "pool_qwen7.jsonl", "w") as fq:
        for k, it in sorted(out.items()):
            j = json.dumps({"rid": f"pool|{k}", "prompt": core.cot_prompt(it["query"]), "n": 8, "max_tokens": 4096}) + "\n"
            fa.write(j); n_all += 1
            if not (it["role"] == "held" and k in qwen_have):
                fq.write(j); n_q += 1
    print(Counter((v["d"], v["role"]) for v in out.values()), "pool jobs:", n_all, "qwen7:", n_q)


def load_pool8(model):
    """key -> {'d','role','query','gold','S':[...]} with lenient answers for multiple choice."""
    its = items()
    globs = [str(E8 / "out" / model / "pool*.jsonl")]
    if model == "qwen7":
        globs.append(str(ROOT / "results/fresh/out/pool.jsonl"))
    P = {}
    for g in globs:
        for rec in A.iter_records(g):
            k = rec["rid"].split("|", 1)[1]
            if k not in its or k in P:
                continue
            it = its[k]; d = it["d"]; S = []
            for s in rec["samples"]:
                pr = core.parse_response(s["text"], d)
                ans = fix(pr["answer"], s["text"], it["query"])[0] if d in MCQ else pr["answer"]
                S.append({"think": pr["think"], "raw": pr["answer"], "ans": ans, "correct": core.grade(ans, it["answer"], d),
                          "canon": core.canon(ans, d) if ans not in ("", None) else None,
                          "repo_ppl": s.get("repo_ppl", 0.0), "tok": rec["n_in"] + s["n_out"], "finish": s.get("finish")})
            P[k] = {"d": d, "role": it["role"], "query": it["query"], "gold": it["answer"], "S": S}
    return P


def mem(s):
    return core.memory_view({"think": s["think"], "answer": s["raw"]})


def answers_of(rec, d, query):
    out = []
    for s in (rec or {}).get("samples", []):
        a = core.parse_response(s["text"], d)["answer"]
        out.append(fix(a, s["text"], query)[0] if d in MCQ else a)
    return out


def vote(ans, d):
    return A.vote_answer([{"answer": a} for a in ans], d) if ans else ""


def difficulty(S):
    return (sum(s["correct"] for s in S) + 0.5) / (len(S) + 1)


def write_jobs(path, jobs):
    with open(path, "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    print(path, len(jobs), "requests,", sum(j["n"] for j in jobs), "sequences")


# ---------------------------------------------------------------- grid (full design; E3-design subset flagged)
def grid(model):
    P = load_pool8(model); rng = random.Random(f"{SEED}|{model}")
    jobs, meta = [], {}
    for k in sorted(P):
        q = P[k]
        if q["role"] != "fit":
            continue
        S = q["S"]
        right = [i for i, s in enumerate(S) if s["correct"] == 1]; wrong = [i for i, s in enumerate(S) if s["correct"] != 1]
        contested = len(right) >= 3 and len(wrong) >= 3
        if not wrong:
            continue  # all-right question: nothing to learn about wrong answers
        for c, e in CONTESTED:  # every (c, e) with c + e = 1..3 that this question's answers allow
            if c > len(right) or e > len(wrong):
                continue
            e3 = contested or (bool(right) and bool(wrong) and (c, e) in E3_WIDE)
            order = rng.sample(right, c) + rng.sample(wrong, e); rng.shuffle(order)
            rid = f"g|{c}|{e}|{k}"
            jobs.append({"rid": rid, "prompt": core.debate_prompt(q["query"], [mem(S[i]) for i in order]), "n": 2, "max_tokens": 4096})
            wa = [S[i]["canon"] for i in order if S[i]["correct"] != 1]
            meta[rid] = {"c": c, "e": e, "key": k, "mem_idx": order, "e3_design": e3,
                         "wrong_agree": len(wa) >= 2 and len(set(wa)) == 1}
    (E8 / "meta").mkdir(exist_ok=True)
    json.dump(meta, open(E8 / "meta" / f"{model}_grid.json", "w"))
    write_jobs(JOBS / f"{model}_grid.jsonl", jobs)
    print(model, Counter((P[m["key"]]["d"], m["e3_design"]) for m in meta.values()))


def grid_rows(model, P=None):
    P = P or load_pool8(model)
    meta = json.load(open(E8 / "meta" / f"{model}_grid.json"))
    rows = []
    for rec in A.iter_records(str(E8 / "out" / model / "grid*.jsonl")):
        m = meta[rec["rid"]]; q = P[m["key"]]; d = q["d"]; p = difficulty(q["S"])
        for a in answers_of(rec, d, q["query"]):
            rows.append({"d": d, "c": m["c"], "e": m["e"], "p": p, "y": core.grade(a, q["gold"], d), "key": m["key"],
                         "e3": m["e3_design"]})
    return rows


# ---------------------------------------------------------------- response surfaces
def feats(c, e, p, v):
    c, e, p = (np.atleast_1d(np.asarray(x, float)) for x in (c, e, p))
    lp = logit(np.clip(p, 1e-3, 1 - 1e-3)); cols = [lp, c, e, c * e]
    if v >= 2:
        cols += [c * lp, e * lp]
    return np.column_stack(cols)


def fit_surface(rows, v=0):
    from sklearn.linear_model import LogisticRegression
    c, e, p, y = (np.array([r[x] for r in rows], float) for x in ("c", "e", "p", "y"))
    m = LogisticRegression(C=1e4, max_iter=10000).fit(feats(c, e, p, v), y)
    return {"v": v, "coef": m.coef_[0].tolist(), "b": float(m.intercept_[0])}


def f_of(s, c, e, p):
    z = s["b"] + feats(c, e, p, s["v"]) @ np.array(s["coef"])
    return float(1 / (1 + np.exp(-z[0])))


def cv_logloss(rows, v, k=5):
    keys = sorted({r["key"] for r in rows}); fold = dict(zip(keys, np.random.default_rng(0).permutation(len(keys)) % k))
    ll = 0.0
    for f in range(k):
        tr = [r for r in rows if fold[r["key"]] != f]; te = [r for r in rows if fold[r["key"]] == f]
        if not te or len({r["y"] for r in tr}) < 2:
            continue
        s = fit_surface(tr, v)
        for r in te:
            pr = min(max(f_of(s, r["c"], r["e"], r["p"]), 1e-6), 1 - 1e-6)
            ll -= r["y"] * np.log(pr) + (1 - r["y"]) * np.log(1 - pr)
    return ll / len(rows)


def surface_B(rows):
    ll = {v: cv_logloss(rows, v) for v in (0, 2)}
    v = min(ll, key=ll.get)
    s = fit_surface(rows, v); s["cv"] = ll
    return s


def maj3(f):
    return f ** 3 + 3 * f ** 2 * (1 - f)


def maj3h(a, b, c):
    return a * b + a * c + b * c - 2 * a * b * c


def describe(s0):
    """Readable summary of a plain (v=0) surface: logit coefficients and probabilities at difficulty 0.5."""
    co = s0["coef"]
    return {"pull_right": co[1], "push_wrong": -co[2], "interaction": co[3], "slope_difficulty": co[0],
            "none@.5": f_of(s0, 0, 0, 0.5), "1R@.5": f_of(s0, 1, 0, 0.5), "1W@.5": f_of(s0, 0, 1, 0.5), "1R2W@.5": f_of(s0, 1, 2, 0.5)}


# ---------------------------------------------------------------- retrospective: per-task surfaces from E3 (Qwen-7B)
def e3_rows_lenient():
    pool = A.load_pool(str(ROOT / "results/main/pool/*.jsonl"), keep_text=True)
    meta = json.load(open(ROOT / "results/main/e3_meta.json"))
    pc = {}
    for k, P in pool.items():
        corr = [core.grade(fix(s["answer"], s.get("text"), P["query"])[0] if P["dataset"] == "mmlu_pro" else s["answer"], P["gold"], P["dataset"])
                for s in P["samples"]]
        pc[k] = (sum(corr) + 0.5) / (len(corr) + 1)
    rows = []
    for rec in A.iter_records(str(ROOT / "results/e2/out/e3e4/*.jsonl")):
        if not rec["rid"].startswith("e3|"):
            continue
        m = meta[rec["rid"]]; k = m["key"]; P = pool[k]; d = P["dataset"]
        for a in answers_of(rec, d, P["query"]):
            rows.append({"d": d, "c": m["c"], "e": m["e"], "p": pc[k], "y": core.grade(a, P["gold"], d), "key": k})
    return rows, pool


def pertask():
    rows, pool = e3_rows_lenient()
    S = {"pooled": fit_surface(rows)}
    for d in ("gsm8k", "math", "mmlu_pro"):
        S[d] = fit_surface([r for r in rows if r["d"] == d])
    json.dump(S, open(E8 / "qwen7_e3_surfaces.json", "w"), indent=1)
    madr = {r["rid"].split("|", 1)[1]: r for r in A.iter_records(str(ROOT / "results/main/mad/*.jsonl"))}
    L = ["# Qwen-7B response surfaces per task (existing E3 grid; lenient multiple-choice grading; retrospective)", "",
         "| Surface | grid rows | pull of 1 right (logit) | push of 1 wrong (logit) | right x wrong | none shown @p=.5 | "
         "1 right @.5 | 1 wrong @.5 | 1 right + 2 wrong @.5 |", "|---|---|---|---|---|---|---|---|---|"]
    for n, s in S.items():
        t = describe(s); nr = len(rows) if n == "pooled" else sum(r["d"] == n for r in rows)
        L.append(f"| {n} | {nr} | {t['pull_right']:.2f} | {t['push_wrong']:.2f} | {t['interaction']:.2f} | {t['none@.5']:.2f} | "
                 f"{t['1R@.5']:.2f} | {t['1W@.5']:.2f} | {t['1R2W@.5']:.2f} |")
    L += ["", "## MAD on the old test split: measured vs surface prediction, by first-round situation", "",
          "Hard = at most 2 of the 8 first-round answers right; c = right answers among the 3 agents.", "",
          "| Task | situation | questions | predicted per-agent | measured per-agent | predicted MAD | measured MAD | SC-8 |",
          "|---|---|---|---|---|---|---|---|"]
    summary = []
    for d in ("gsm8k", "math", "mmlu_pro"):
        by = defaultdict(lambda: defaultdict(list)); tot = defaultdict(list)
        for k, P in pool.items():
            if P["dataset"] != d or core.split_of(k) != "test":
                continue
            Sm = P["samples"]
            ans = [fix(s["answer"], s.get("text"), P["query"])[0] if d == "mmlu_pro" else s["answer"] for s in Sm]
            cor = [core.grade(x, P["gold"], d) for x in ans]; c = sum(cor[:3]); n8 = sum(cor); p = (n8 + 0.5) / 9
            f = f_of(S[d], c, 3 - c, p); fp = f_of(S["pooled"], c, 3 - c, p)
            r2 = answers_of(madr.get(k), d, P["query"]); g2 = [core.grade(x, P["gold"], d) for x in r2]
            meas = core.grade(vote(r2, d), P["gold"], d); sc8 = core.grade(vote(ans, d), P["gold"], d)
            b = (int(c), "hard" if n8 <= 2 else "not hard")
            for key, val in (("pa", f), ("ma", np.mean(g2) if g2 else 0.0), ("pm", maj3(f)), ("mm", meas), ("sc", sc8)):
                by[b][key].append(val)
            for key, val in (("pm", maj3(f)), ("pp", maj3(fp)), ("mm", meas), ("sc", sc8)):
                tot[key].append(val)
        for b in sorted(by):
            v = by[b]
            if len(v["pm"]) >= 5:
                L.append(f"| {d} | c={b[0]}, {b[1]} | {len(v['pm'])} | {np.mean(v['pa']):.2f} | {np.mean(v['ma']):.2f} | "
                         f"{100*np.mean(v['pm']):.0f}% | {100*np.mean(v['mm']):.0f}% | {100*np.mean(v['sc']):.0f}% |")
        summary.append(f"| {d} | {len(tot['mm'])} | {100*np.mean(tot['mm']):.1f} | {100*np.mean(tot['pp']):.1f} | "
                       f"{100*np.mean(tot['pm']):.1f} | {100*np.mean(tot['sc']):.1f} |")
    L += ["", "## Totals (old test split)", "", "| Task | n | measured MAD | pooled-surface prediction | per-task prediction | SC-8 |",
          "|---|---|---|---|---|---|"] + summary
    open(E8 / "qwen7_pertask.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------- predictions (written before any held-out debate)
def round1_baselines(q):
    d = q["d"]; S = q["S"]; a = [s["ans"] for s in S]
    g = lambda ans: core.grade(vote(ans, d), q["gold"], d)  # noqa: E731
    return {"CoT": S[0]["correct"], "Vote-R1(3)": g(a[:3]), "SC-6": g(a[:6]), "SC-8": g(a)}


def het_order(k):
    o = HET[:]; random.Random(f"{SEED}|het|{k}").shuffle(o)
    return o


def cell_predictions(H, sA, sB, pooled):
    per_q = {}
    for k, q in H.items():
        S = q["S"]; c = sum(s["correct"] for s in S[:3]); p = difficulty(S)
        keep = objective_mask([S[i]["repo_ppl"] for i in range(3)])
        kept = [i for i in range(3) if keep[i]]; c2 = sum(S[i]["correct"] for i in kept)
        per_q[k] = {"c": c, "p": p, "A": maj3(f_of(sA, c, 3 - c, p)), "B": maj3(f_of(sB, c, 3 - c, p)),
                    "pooled": maj3(f_of(pooled, c, 3 - c, p)), "B_m2o": maj3(f_of(sB, c2, len(kept) - c2, p)),
                    "kept": kept, **round1_baselines(q)}
    return per_q


def predict(n_boot=200):
    its = items(); pools = {m: load_pool8(m) for m in MODELS}
    pooled = json.load(open(E8 / "qwen7_e3_surfaces.json"))["pooled"]
    preds = {"cells": {}, "het": {}, "pooled_qwen7_surface": pooled}
    surfB = {}
    for m in MODELS:
        P = pools[m]; rows = grid_rows(m, P)
        for d in TASKS:
            R = [r for r in rows if r["d"] == d]; RA = [r for r in R if r["e3"]]
            sA = fit_surface(RA, 0); sB = surface_B(R); s0 = fit_surface(R, 0); surfB[(m, d)] = sB
            H = {k: q for k, q in P.items() if q["role"] == "held" and q["d"] == d}
            per_q = cell_predictions(H, sA, sB, pooled)
            byq = defaultdict(list)
            for r in R:
                byq[r["key"]].append(r)
            qs = sorted(byq); rng = np.random.default_rng(0); boot = []
            for _ in range(n_boot):  # cluster bootstrap over fit questions, surface B refitted with the same model form
                sb = fit_surface([r for kk in rng.choice(qs, len(qs)) for r in byq[kk]], sB["v"])
                boot.append(np.mean([maj3(f_of(sb, v["c"], 3 - v["c"], v["p"])) for v in per_q.values()]))
            mean = lambda key: float(np.mean([v[key] for v in per_q.values()]))  # noqa: E731
            cell = {"model": m, "task": d, "n_held": len(H), "n_fit_questions": len(qs), "n_rows": len(R), "n_rows_A": len(RA),
                    "surface_A": sA, "surface_B": sB, "plain_full": s0, "describe": describe(s0),
                    "pred_A": mean("A"), "pred_B": mean("B"), "pred_B_lo": float(np.percentile(boot, 5)),
                    "pred_B_hi": float(np.percentile(boot, 95)), "pred_pooled": mean("pooled"), "pred_B_M2O": mean("B_m2o"),
                    "Vote-R1(3)": mean("Vote-R1(3)"), "SC-6": mean("SC-6"), "SC-8": mean("SC-8"), "CoT": mean("CoT"),
                    "blind": not (m == "qwen7" and d in ("math", "mmlu_pro")), "per_q": per_q}
            cell["router"] = "debate" if cell["pred_B"] > cell["SC-8"] else "vote"
            preds["cells"][f"{m}/{d}"] = cell
    for d in TASKS:
        ks = sorted(k for k, it in its.items() if it["role"] == "held" and it["d"] == d)
        pq = {}
        for k in ks:
            first = {m: pools[m][k]["S"][0]["correct"] for m in HET}; c = sum(first.values())
            pm = {m: f_of(surfB[(m, d)], c, 3 - c, difficulty(pools[m][k]["S"])) for m in HET}
            pq[k] = {"c": c, "order": het_order(k), "pred": maj3h(*pm.values()), "per_model": pm,
                     "R1_vote": core.grade(vote([pools[m][k]["S"][0]["ans"] for m in het_order(k)], d), its[k]["answer"], d)}
        preds["het"][d] = {"pred": float(np.mean([v["pred"] for v in pq.values()])),
                           "R1_vote": float(np.mean([v["R1_vote"] for v in pq.values()])), "per_q": pq}
    json.dump(preds, open(E8 / "predictions.json", "w"))
    L = ["# E8 predictions, written before any held-out debate was run", "",
         "Accuracy %, 200 held-out questions per cell, lenient grading for multiple choice. A = surface fitted on the "
         "original E3 grid design; B = surface fitted on the full grid (model form chosen by cross-validation on the fit "
         "rows). 90% interval for B from a cluster bootstrap over fit questions.", "",
         "| Cell | blind | fit q / rows (A rows) | B form | SC-8 | Vote-R1(3) | pred. MAD, A | pred. MAD, B [90%] | "
         "pooled Qwen surface | pred. M2(O) − MAD (B) | router (B vs SC-8) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, c in preds["cells"].items():
        L.append(f"| {name} | {'yes' if c['blind'] else 'no'} | {c['n_fit_questions']} / {c['n_rows']} ({c['n_rows_A']}) | "
                 f"{'plain' if c['surface_B']['v'] == 0 else 'difficulty interactions'} | {100*c['SC-8']:.1f} | {100*c['Vote-R1(3)']:.1f} | "
                 f"{100*c['pred_A']:.1f} | {100*c['pred_B']:.1f} [{100*c['pred_B_lo']:.1f}, {100*c['pred_B_hi']:.1f}] | "
                 f"{100*c['pred_pooled']:.1f} | {100*(c['pred_B_M2O']-c['pred_B']):+.1f} | {c['router']} |")
    L += ["", "## Response to right and wrong answers per cell (plain surface on all fit rows)", "",
          "| Cell | pull of 1 right (logit) | push of 1 wrong (logit) | right x wrong | none shown @.5 | 1 right @.5 | "
          "1 wrong @.5 | 1 right + 2 wrong @.5 |", "|---|---|---|---|---|---|---|---|"]
    for name, c in preds["cells"].items():
        t = c["describe"]
        L.append(f"| {name} | {t['pull_right']:.2f} | {t['push_wrong']:.2f} | {t['interaction']:.2f} | {t['none@.5']:.2f} | "
                 f"{t['1R@.5']:.2f} | {t['1W@.5']:.2f} | {t['1R2W@.5']:.2f} |")
    L += ["", "## Mixed-model debate (qwen7 + llama8 + phi4, one first-round answer each)", "",
          "| Task | first-round vote of the three | predicted mixed debate (B surfaces) |", "|---|---|---|"]
    for d, h in preds["het"].items():
        L.append(f"| {d} | {100*h['R1_vote']:.1f} | {100*h['pred']:.1f} |")
    open(E8 / "predictions.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------- round-2 jobs on held-out questions
def round2(model):
    P = load_pool8(model)
    have = {r["rid"].split("|", 1)[1] for r in A.iter_records(str(ROOT / "results/fresh/out/mad.jsonl"))} if model == "qwen7" else set()
    jobs = []
    for k in sorted(P):
        q = P[k]
        if q["role"] != "held":
            continue
        S = q["S"]; mems = [mem(S[i]) for i in range(3)]
        if k not in have:
            jobs.append({"rid": f"mad|{k}", "prompt": core.debate_prompt(q["query"], mems), "n": 3, "max_tokens": 4096})
        keep = objective_mask([S[i]["repo_ppl"] for i in range(3)])
        jobs.append({"rid": f"m2o|{k}", "prompt": core.debate_prompt(q["query"], [mems[i] for i in range(3) if keep[i]]),
                     "n": 3, "max_tokens": 4096})
    write_jobs(JOBS / f"{model}_round2.jsonl", jobs)


def het():
    its = items(); pools = {m: load_pool8(m) for m in HET}
    jobs = []
    for k in sorted(its):
        if its[k]["role"] != "held":
            continue
        mems = [mem(pools[m][k]["S"][0]) for m in het_order(k)]
        jobs.append({"rid": f"het|{k}", "prompt": core.debate_prompt(its[k]["query"], mems), "n": 1, "max_tokens": 4096})
    write_jobs(JOBS / "het.jsonl", jobs)


# ---------------------------------------------------------------- evaluation (fixed before the held-out debates were run)
def measured(model, its):
    globs = [str(E8 / "out" / model / "round2*.jsonl")]
    if model == "qwen7":
        globs.append(str(ROOT / "results/fresh/out/mad.jsonl"))
    out = defaultdict(dict)
    for g in globs:
        for rec in A.iter_records(g):
            kind, k = rec["rid"].split("|", 1)
            if k in its and k not in out[kind]:
                it = its[k]; out[kind][k] = core.grade(vote(answers_of(rec, it["d"], it["query"]), it["d"]), it["answer"], it["d"])
    return out


def paired_boot(a, b, n=10000, seed=0):
    a, b = np.asarray(a, float), np.asarray(b, float); rng = np.random.default_rng(seed); i = rng.integers(0, len(a), (n, len(a)))
    d = (a[i] - b[i]).mean(1)
    return float((a - b).mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def evaluate():
    its = items(); preds = json.load(open(E8 / "predictions.json"))
    meas = {m: measured(m, its) for m in MODELS}
    L = ["# E8 results: predictions (written beforehand) vs measured", ""]
    summ = {"H1": {}, "H5": {}}
    not_run = []
    rows, cells = [], preds["cells"]
    for name, c in cells.items():
        m = c["model"]; ks = sorted(c["per_q"]); M = meas[m]
        miss = [k for k in ks if k not in M.get("mad", {})]
        ks = [k for k in ks if k not in miss]
        if not ks:  # no held-out run for this cell yet (deviation: reported as not run, excluded from H1-H6)
            not_run.append(name); continue
        mad = np.array([M["mad"][k] for k in ks]); pq = c["per_q"]
        m2o = np.array([M.get("m2o", {}).get(k, np.nan) for k in ks])
        r = {"cell": name, "model": m, "task": c["task"], "blind": c["blind"], "n": len(ks), "missing": len(miss),
             "MAD": mad.mean(), "M2O": np.nanmean(m2o), "SC-8": np.mean([pq[k]["SC-8"] for k in ks]),
             "SC-6": np.mean([pq[k]["SC-6"] for k in ks]), "Vote-R1(3)": np.mean([pq[k]["Vote-R1(3)"] for k in ks]),
             "A": np.mean([pq[k]["A"] for k in ks]), "B": np.mean([pq[k]["B"] for k in ks]), "pooled": np.mean([pq[k]["pooled"] for k in ks]),
             "B_M2O": np.mean([pq[k]["B_m2o"] for k in ks]), "B_lo": c["pred_B_lo"], "B_hi": c["pred_B_hi"], "router": c["router"],
             "mad_q": mad, "sc8_q": np.array([pq[k]["SC-8"] for k in ks]), "ks": ks}
        r["MAD_ci"] = A.bootstrap_ci(mad)[1:]; r["MAD_minus_SC8"] = paired_boot(mad, r["sc8_q"])
        ok = ~np.isnan(m2o); r["n_m2o"] = int(ok.sum())
        r["M2O_minus_MAD"] = paired_boot(m2o[ok], mad[ok]) if ok.any() else (np.nan, np.nan, np.nan)
        rows.append(r)
    L += ["## Plain debate (MAD): measured vs predicted, per cell", "",
          "| Cell | blind | n | measured MAD [95% CI] | pred. B [90%] | pred. A | pooled Qwen | Vote-R1(3) | SC-8 | MAD − SC-8 measured [95% CI] | pred. B − SC-8 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['cell']} | {'yes' if r['blind'] else 'no'} | {r['n']} | {100*r['MAD']:.1f} [{100*r['MAD_ci'][0]:.1f}, {100*r['MAD_ci'][1]:.1f}] | "
                 f"{100*r['B']:.1f} [{100*r['B_lo']:.1f}, {100*r['B_hi']:.1f}] | {100*r['A']:.1f} | {100*r['pooled']:.1f} | "
                 f"{100*r['Vote-R1(3)']:.1f} | {100*r['SC-8']:.1f} | {100*r['MAD_minus_SC8'][0]:+.1f} [{100*r['MAD_minus_SC8'][1]:+.1f}, "
                 f"{100*r['MAD_minus_SC8'][2]:+.1f}] | {100*(r['B']-r['SC-8']):+.1f} |")
    blind = [r for r in rows if r["blind"]]
    summ["not_run"] = not_run
    if not_run:
        L += ["", f"Cells without held-out runs (not scored; excluded from every test below): {', '.join(not_run)}."]
    # H1: mean absolute error over blind cells, with a bootstrap over questions within cells
    def mae(key, rs, idx=None):
        return np.mean([abs((r["mad_q"][idx[j]].mean() if idx else r["MAD"]) - r[key]) for j, r in enumerate(rs)])
    rng = np.random.default_rng(1); bootd = defaultdict(list)
    for _ in range(2000):
        idx = [rng.integers(0, r["n"], r["n"]) for r in blind]
        e = {k: mae(k, blind, idx) for k in ("B", "A", "pooled", "Vote-R1(3)")}
        for k in ("A", "pooled", "Vote-R1(3)"):
            bootd[k].append(e[k] - e["B"])
    L += ["", f"## H1 (primary): mean absolute error of predicted MAD accuracy over the {len(blind)} blind cells", "",
          "| Predictor | MAE (points) | its MAE minus B's [95% CI] |", "|---|---|---|"]
    for k, lab in (("B", "B: full-design surface"), ("A", "A: E3-design surface"), ("pooled", "pooled Qwen-7B surface (transfer)"),
                   ("Vote-R1(3)", "no change: debate = first-round vote of 3")):
        d0 = mae(k, blind) - mae("B", blind)  # point estimate; the interval is the bootstrap percentile interval
        extra = "–" if k == "B" else f"{100*d0:+.1f} [{100*np.percentile(bootd[k], 2.5):+.1f}, {100*np.percentile(bootd[k], 97.5):+.1f}]"
        L.append(f"| {lab} | {100*mae(k, blind):.1f} | {extra} |")
        summ["H1"][k] = {"mae": float(mae(k, blind))} if k == "B" else {
            "mae": float(mae(k, blind)), "minus_B": float(d0),
            "ci": [float(np.percentile(bootd[k], 2.5)), float(np.percentile(bootd[k], 97.5))]}
    # H2/H3: recognition on multiple choice: residual measured - predicted, by task type
    L += ["", "## H2 and H3: residual (measured − predicted MAD), multiple choice vs maths", "",
          "| Model | MATH, A | MMLU-Pro, A | CSQA, A | MATH, B | MMLU-Pro, B | CSQA, B |", "|---|---|---|---|---|---|---|"]
    h2 = 0
    for m in MODELS:
        rr = {r["task"]: r for r in rows if r["model"] == m}
        if len(rr) < 3:
            continue
        res = {(t, s): rr[t]["MAD"] - rr[t][s] for t in TASKS for s in ("A", "B")}
        h2 += res[("mmlu_pro", "A")] > res[("math", "A")] and res[("csqa", "A")] > res[("math", "A")]
        L.append(f"| {m} | " + " | ".join(f"{100*res[(t, s)]:+.1f}" for s in ("A", "B") for t in TASKS) + " |")
    mcqA = np.mean([abs(r["MAD"] - r["A"]) for r in rows if r["task"] in MCQ]); mcqB = np.mean([abs(r["MAD"] - r["B"]) for r in rows if r["task"] in MCQ])
    summ["H2"] = int(h2); summ["H3"] = {"A": float(mcqA), "B": float(mcqB)}
    L += ["", f"- H2: models where both multiple-choice residuals (A) exceed the MATH residual (A): {h2} of {len(MODELS)}.",
          f"- H3: mean |residual| on multiple-choice cells: A {100*mcqA:.1f}, B {100*mcqB:.1f} points."]
    # H4: masking
    L += ["", "## H4: MAD-M2(O) (the paper's objective mask): measured vs predicted, per cell", "",
          "| Cell | measured M2(O) | predicted M2(O) (B) | measured M2(O) − MAD [95% CI] | predicted M2(O) − MAD |", "|---|---|---|---|---|"]
    sign = 0
    for r in rows:
        md, lo, hi = r["M2O_minus_MAD"]; pd = r["B_M2O"] - r["B"]
        sign += (np.sign(md) == np.sign(pd)) if r["blind"] else 0
        L.append(f"| {r['cell']} | {100*r['M2O']:.1f} | {100*r['B_M2O']:.1f} | {100*md:+.1f} [{100*lo:+.1f}, {100*hi:+.1f}] | {100*pd:+.1f} |")
    summ["H4"] = {"sign_ok": int(sign), "n_blind": len(blind), "mae": float(np.mean([abs(r["M2O"] - r["B_M2O"]) for r in blind]))}
    L.append(f"- Sign of M2(O) − MAD predicted correctly in {sign} of {len(blind)} blind cells; "
             f"MAE of predicted M2(O): {100*np.mean([abs(r['M2O'] - r['B_M2O']) for r in blind]):.1f} points.")
    # H5: mixed-model debate
    L += ["", "## H5: mixed-model debate (qwen7 + llama8 + phi4)", "",
          "| Task | n | measured mixed debate | predicted | first-round vote of the three | best single-model MAD | mixed − best MAD [95% CI] |",
          "|---|---|---|---|---|---|---|"]
    hm = {m: defaultdict(dict) for m in HET}
    for m in HET:
        for rec in A.iter_records(str(E8 / "out" / m / "het*.jsonl")):
            k = rec["rid"].split("|", 1)[1]
            if k in its:
                a = answers_of(rec, its[k]["d"], its[k]["query"])
                hm[m][k] = a[0] if a else ""
    for d in TASKS:
        H = preds["het"][d]["per_q"]; ks = sorted(k for k in H if all(k in hm[m] and k in meas[m].get("mad", {}) for m in HET))
        if not ks:
            continue
        mixed = np.array([core.grade(vote([hm[m][k] for m in H[k]["order"]], d), its[k]["answer"], d) for k in ks])
        best = max(HET, key=lambda m: np.mean([meas[m]["mad"][k] for k in ks]))
        bm = np.array([meas[best]["mad"][k] for k in ks]); dd = paired_boot(mixed, bm)
        summ["H5"][d] = {"n": len(ks), "mixed": float(mixed.mean()), "pred": float(np.mean([H[k]["pred"] for k in ks])),
                         "R1_vote": float(np.mean([H[k]["R1_vote"] for k in ks])), "best": best, "best_mad": float(bm.mean()),
                         "diff": dd}
        L.append(f"| {d} | {len(ks)} | {100*mixed.mean():.1f} | {100*np.mean([H[k]['pred'] for k in ks]):.1f} | "
                 f"{100*np.mean([H[k]['R1_vote'] for k in ks]):.1f} | {best} {100*bm.mean():.1f} | {100*dd[0]:+.1f} [{100*dd[1]:+.1f}, {100*dd[2]:+.1f}] |")
    # H6: correlation of predicted and measured gain over voting, and the router
    g_pred = np.array([r["B"] - r["SC-8"] for r in blind]); g_meas = np.array([r["MAD"] - r["SC-8"] for r in blind])
    rr = float(np.corrcoef(g_pred, g_meas)[0, 1]) if len(blind) > 2 else float("nan")
    router = np.mean([r["MAD"] if r["router"] == "debate" else r["SC-8"] for r in blind])
    L += ["", "## H6: predicted vs measured gain of debate over the vote of 8, and a router", "",
          f"- Pearson r between predicted and measured (MAD − SC-8) over {len(blind)} blind cells: {rr:.2f}",
          f"- Sign agreement: {int(np.sum(np.sign(g_pred) == np.sign(g_meas)))} of {len(blind)}",
          f"- Router (debate where B predicts MAD > SC-8, else vote), mean over blind cells: {100*router:.1f}%; "
          f"always debate {100*np.mean([r['MAD'] for r in blind]):.1f}%; always vote {100*np.mean([r['SC-8'] for r in blind]):.1f}%"]
    summ["H6"] = {"r": rr, "sign_ok": int(np.sum(np.sign(g_pred) == np.sign(g_meas))), "n": len(blind), "router": float(router),
                  "always_debate": float(np.mean([r["MAD"] for r in blind])), "always_vote": float(np.mean([r["SC-8"] for r in blind]))}
    json.dump(summ, open(E8 / "summary.json", "w"), default=float, indent=1)
    json.dump([{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items() if k not in ("ks",)} for r in rows],
              open(E8 / "results.json", "w"), default=float)
    open(E8 / "results.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"select": select, "pertask": pertask, "predict": predict, "het": het, "eval": evaluate}.get(cmd, lambda: None)()
    if cmd in ("grid", "round2"):
        {"grid": grid, "round2": round2}[cmd](sys.argv[2])
