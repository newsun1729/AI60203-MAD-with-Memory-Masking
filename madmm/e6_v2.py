"""Select-or-Debate v2 (exploratory, after the pre-registered E6 runs).

Two changes to v1, both from the E6 caveats:
  1. Combiners are trained on lenient MMLU-Pro labels (option text mapped to its letter, madmm.mmlu_lenient.fix),
     and agreement / votes use the mapped answers, so an option-text answer is no longer "wrong" by construction.
  2. The maths verifier (Qwen2.5-Math-PRM-7B: lowest and last step score) is added as a feature on maths questions.
Everything else is v1: same policy family, same grid, same fitted surface, same two budgets, tuned on cal only.
The test split was already used for v1, so v2 results are exploratory.

python -m madmm.e6_v2 search results/e6v2 <new_jobs.jsonl>     combiners, grid search, plan, jobs for new contexts
python -m madmm.e6_v2 eval   results/e6v2 '<round2 glob>'        real-run evaluation, strict and lenient grading
"""
import itertools
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from madmm import analysis as A
from madmm import core
from madmm import e6_policy as P
from madmm.mmlu_lenient import fix

ROOT = core.ROOT
PRM = ["prm", "prm_last"]
COMB = {"v2free": P.FREE + PRM, "v2full": P.FULL + PRM}
MODELS = {}  # name -> (cols, median, scaler, logistic model), filled by train()
NAMES = {"SoD2-full-acc": ("v2full", 1.0), "SoD2-free-cheap": ("v2free", 0.6)}


def lenient_pool():
    pool = A.load_pool(str(ROOT / "results/main/pool/*.jsonl"), keep_text=True)
    for P_ in pool.values():
        if P_["dataset"] == "mmlu_pro":
            for s in P_["samples"]:
                s["answer"] = fix(s["answer"], s.get("text"), P_["query"])[0]
    return pool


def questions(pool):
    """v1 questions with labels, canon, agreement, difficulty and resolve outcome recomputed on lenient answers."""
    Q = P.load_questions()
    for k, q in Q.items():
        Pk = pool[k]; d = Pk["dataset"]
        if d != "mmlu_pro":
            continue
        S = Pk["samples"]
        ys = [core.grade(s["answer"], Pk["gold"], d) for s in S]
        for i, a in enumerate(q["agents"]):
            a["y"] = ys[i]; a["canon"] = core.canon(S[i]["answer"], d) if S[i]["answer"] else None
        for i, a in enumerate(q["agents"]):
            a["agree3"] = sum(q["agents"][j]["canon"] == a["canon"] and a["canon"] is not None for j in range(3) if j != i) / 2
        q["p"] = (sum(ys) + 0.5) / 9
        q["resolve_correct"] = A.graded_vote(S[3:6], d, Pk["gold"])
    return Q


def train(Q):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    cal = [q for q in Q.values() if q["split"] == "cal"]
    out = {}
    for name, cols in COMB.items():
        allX = np.array([[a.get(c, np.nan) if a.get(c) is not None else np.nan for c in cols] for q in cal for a in q["agents"]], float)
        med = np.nanmedian(allX, axis=0)

        def XY(qs):
            return (np.vstack([P.feats(q["agents"], cols, med) for q in qs]),
                    np.array([a["y"] for q in qs for a in q["agents"]]))
        rng = np.random.default_rng(0); folds = rng.permutation(len(cal)) % 5
        for f in range(5):  # out-of-fold scores on cal, as in v1
            tr = [q for q, ff in zip(cal, folds) if ff != f]; te = [q for q, ff in zip(cal, folds) if ff == f]
            X, y = XY(tr); sc = StandardScaler().fit(X)
            m = LogisticRegression(C=0.5, max_iter=5000).fit(sc.transform(X), y)
            for q in te:
                for a, pp in zip(q["agents"], m.predict_proba(sc.transform(P.feats(q["agents"], cols, med)))[:, 1]):
                    a[f"s_{name}"] = float(pp)
        X, y = XY(cal); sc = StandardScaler().fit(X)
        m = LogisticRegression(C=0.5, max_iter=5000).fit(sc.transform(X), y)
        for q in Q.values():
            if q["split"] != "cal":
                for a, pp in zip(q["agents"], m.predict_proba(sc.transform(P.feats(q["agents"], cols, med)))[:, 1]):
                    a[f"s_{name}"] = float(pp)
        out[name] = {"cols": cols, "coef": m.coef_.tolist()}
        MODELS[name] = (cols, med, sc, m)
    return out


_v1_cost = P.score_cost


def score_cost(q, pol):
    """v1 costs, plus the verifier reading each maths answer once (prefill only, counted like any other token)."""
    s = pol["score"]
    if s not in COMB:
        return _v1_cost(q, pol)
    c = _v1_cost(q, dict(pol, score="full")) if s == "v2full" else 0.0
    if q["ds"] != "mmlu_pro":
        c += sum(a["n_in"] + a["n_out"] for a in q["agents"])
    return c


P.score_cost = score_cost  # e6_policy.simulate looks this up at call time


def within_auroc(Q, key, split="test"):
    v = []
    for q in Q.values():
        if q["split"] != split:
            continue
        ys = [a["y"] for a in q["agents"]]; ss = [a.get(key) for a in q["agents"]]
        pos = [s for s, y in zip(ss, ys) if y == 1]; neg = [s for s, y in zip(ss, ys) if y == 0]
        if pos and neg:
            v.append(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))
    return float(np.mean(v))


def search(out_dir, jobs_path):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    pool = lenient_pool(); Q = questions(pool); comb = train(Q); th = P.surface()
    # v1 combiners re-trained on lenient labels, for the AUROC comparison only
    old = dict(COMB); COMB.clear(); COMB.update({"l_free": P.FREE, "l_full": P.FULL}); train(Q); COMB.clear(); COMB.update(old)
    cal = [q for q in Q.values() if q["split"] == "cal"]; test = [q for q in Q.values() if q["split"] == "test"]
    mad_cal = P.evaluate(cal, {"score": "all"}, th)
    rows = []
    for score in COMB:
        for vals in itertools.product(*P.GRID.values()):
            pol = dict(zip(P.GRID, vals)); pol["score"] = score
            if pol["t_sel"] is not None and pol["t_stop"] is not None and pol["t_stop"] >= pol["t_sel"]:
                continue
            a, t, acts = P.evaluate(cal, pol, th)
            rows.append((a, t, pol, acts))
    chosen = {}
    for name, (score, budget) in NAMES.items():
        ok = [r for r in rows if r[2]["score"] == score and r[1] <= budget * mad_cal[1]]
        chosen[name] = max(ok, key=lambda r: (round(r[0], 4), -r[1]))
    L = ["# Select-or-Debate v2: lenient MMLU-Pro labels + maths verifier (search on cal; exploratory)", "",
         "## Within-question AUROC of the combiners (test split, lenient labels)", "",
         "| Combiner | all | maths only |", "|---|---|---|"]
    for key in ("s_l_free", "s_v2free", "s_l_full", "s_v2full"):
        mq = {k: q for k, q in Q.items() if q["ds"] != "mmlu_pro"}
        L.append(f"| {key[2:]} | {within_auroc(Q, key):.3f} | {within_auroc(mq, key):.3f} |")
    L += ["", f"MAD on cal (predicted): {100*mad_cal[0]:.1f}%, {mad_cal[1]:.0f} tok/q.", "",
          "| Policy | thresholds | cal acc (pred.) | cal tok | test acc (pred.) | test tok | actions on test |", "|---|---|---|---|---|---|---|"]
    plan = {}
    for name, (a, t, pol, _) in chosen.items():
        a2, t2, acts = P.evaluate(test, pol, th)
        L.append(f"| {name} | " + ", ".join(f"{k}={v}" for k, v in pol.items() if k != "score") +
                 f" | {100*a:.1f} | {t:.0f} | {100*a2:.1f} | {t2:.0f} | " +
                 ", ".join(f"{k} {100*v:.0f}%" for k, v in sorted(acts.items())) + " |")
        plan[name] = {k: list(P.decide(q, pol)) for k, q in Q.items() if q["split"] == "test"}
    # jobs: only round-2 contexts not already run (MAD = all three kept; v1 SoD contexts in results/e6/out)
    have = {r["rid"] for r in A.iter_records(str(ROOT / "results/e6/out/*.jsonl"))}
    jobs = {}
    for name, pl in plan.items():
        for k, (act, arg) in pl.items():
            if act == "debate" and arg and arg != [0, 1, 2]:
                rid = f"sod|{k}|{''.join(map(str, arg))}"
                if rid not in have and rid not in jobs:
                    Sm = pool[k]["samples"]
                    mems = [core.memory_view(Sm[i]) for i in arg]
                    jobs[rid] = {"rid": rid, "prompt": core.debate_prompt(pool[k]["query"], mems), "n": 3, "max_tokens": 4096}
    with open(jobs_path, "w") as f:
        for j in jobs.values():
            f.write(json.dumps(j) + "\n")
    L += ["", f"New round-2 contexts to run: {len(jobs)} (others reuse MAD or v1 runs)."]
    json.dump({"chosen": {n: {"pol": r[2], "cal_acc": r[0], "cal_tok": r[1]} for n, r in chosen.items()}, "combiners": comb},
              open(out / "policies.json", "w"))
    json.dump({k: [{f"s_{s}": a.get(f"s_{s}") for s in COMB} for a in q["agents"]] for k, q in Q.items()},
              open(out / "scores.json", "w"))
    json.dump(plan, open(out / "plan.json", "w"))
    open(out / "search.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print({n: dict(Counter(v[0] for v in pl.values())) for n, pl in plan.items()})


if __name__ == "__main__" and sys.argv[1] == "search":
    search(sys.argv[2], sys.argv[3])


def evaluate_real(out_dir, glob_):
    """Real runs on the 2,300 test questions under strict and lenient MMLU-Pro grading.
    Every method is re-scored with the same rule. Round-2 answers come from MAD, v1 and v2 runs."""
    out = Path(out_dir)
    plans = {**json.load(open(ROOT / "results/e6/e6_plan.json")), **json.load(open(out / "plan.json"))}
    sc1 = json.load(open(ROOT / "results/e6/e6_scores.json")); sc2 = json.load(open(out / "scores.json"))
    wkey = {"SoD-full-acc": (sc1, "s_full"), "SoD-free-cheap": (sc1, "s_free"),
            "SoD2-full-acc": (sc2, "s_v2full"), "SoD2-free-cheap": (sc2, "s_v2free")}
    recs = {}
    for g in (str(ROOT / "results/main/mad/*.jsonl"), str(ROOT / "results/main/m2o/*.jsonl"),
              str(ROOT / "results/main/m2s/*.jsonl"), str(ROOT / "results/e6/out/*.jsonl"), glob_):
        for r in A.iter_records(g):
            recs[r["rid"]] = r
    pt, pg = {}, {}
    for r in A.iter_records(str(ROOT / "results/e3k/out/ptrue/*.jsonl")):
        _, k, i = r["rid"].split("|")
        if int(i) < 3:
            pt[k] = pt.get(k, 0) + r["n_in"] + 1
    from madmm.e6_eval import toks, wvote
    for r in A.iter_records(str(ROOT / "results/e3k/out/program/*.jsonl")):
        pg[r["rid"].split("|", 1)[1]] = toks(r)
    per = json.load(open(ROOT / "results/main/e2_per_question.json"))
    strict_pool = A.load_pool(str(ROOT / "results/main/pool/*.jsonl"), keep_text=True)
    len_pool = lenient_pool()
    keys = sorted(plans["SoD-full-acc"])
    R, T, missing = {}, {}, Counter()
    for mode, pool in (("strict", strict_pool), ("lenient", len_pool)):
        res = defaultdict(dict); tok = defaultdict(dict)
        for k in keys:
            Pk = pool[k]; d = Pk["dataset"]; gold = Pk["gold"]; S = Pk["samples"]

            def r2(rid):
                rec = recs.get(rid)
                if not (rec and rec.get("samples")):
                    return [], 0
                a = [core.parse_response(s["text"], d)["answer"] for s in rec["samples"]]
                if mode == "lenient" and d == "mmlu_pro":
                    a = [fix(x, s["text"], Pk["query"])[0] for x, s in zip(a, rec["samples"])]
                return a, toks(rec)

            def vote(a):
                return A.vote_answer([{"answer": x} for x in a], d) if a else ""
            r1 = sum(s["n_in"] + s["n_out"] for s in S[:3]); r1a = [s["answer"] for s in S[:3]]
            for m, pre in (("MAD", "mad"), ("MAD-M2(O)", "m2o"), ("MAD-M2(S)", "m2s")):
                a, t = r2(f"{pre}|{k}")
                res[m][k] = core.grade(vote(a), gold, d); tok[m][k] = per[k][m][1]  # stored full cost (round 1 + checks + round 2)
            res["SC-8"][k] = core.grade(vote([s["answer"] for s in S]), gold, d)
            tok["SC-8"][k] = per[k]["SC-8"][1]
            agree = len({core.canon(x, d) for x in r1a}) == 1 and r1a[0] not in ("", None)
            res["Agreement gate"][k] = core.grade(r1a[0], gold, d) if agree else res["MAD"][k]
            tok["Agreement gate"][k] = r1 if agree else tok["MAD"][k]
            for name, (scs, skey) in wkey.items():
                act, arg = plans[name][k]
                w1 = [scs[k][i][skey] or 0.0 for i in range(3)]
                cost = r1 + ((pt.get(k, 0) + pg.get(k, 0)) if "full" in name else 0)
                if name.startswith("SoD2") and d != "mmlu_pro":
                    cost += r1  # verifier prefill over the three answers
                if act in ("stop", "select"):
                    ans = S[arg]["answer"]
                elif act == "resolve":
                    ans = wvote(r1a + [s["answer"] for s in S[3:6]], w1 + [np.mean(w1)] * 3, d)
                    cost += sum(s["n_in"] + s["n_out"] for s in S[3:6])
                else:
                    rid = f"mad|{k}" if arg == [0, 1, 2] else f"sod|{k}|{''.join(map(str, arg))}"
                    a2, t2 = r2(rid)
                    if not a2:
                        missing[name] += 1
                    wk = np.mean([w1[i] for i in arg]) if arg else np.mean(w1)
                    ans = wvote(r1a + a2, w1 + [wk] * len(a2), d); cost += t2
                res[name][k] = core.grade(ans, gold, d); tok[name][k] = cost
        R[mode], T[mode] = res, tok
    # sanity: strict re-scoring matches the stored per-question results
    v1 = json.load(open(ROOT / "results/e6/e6_real_perq.json"))
    chk = {m: sum(R["strict"][m][k] != per[k][m][0] for k in keys) for m in ("MAD", "MAD-M2(O)", "MAD-M2(S)", "SC-8")}
    chk.update({m: sum(R["strict"][m][k] != v1[m][k] for k in keys) for m in ("SoD-full-acc", "SoD-free-cheap")})
    order = ["MAD", "MAD-M2(S)", "MAD-M2(O)", "SC-8", "Agreement gate", "SoD-full-acc", "SoD-free-cheap", "SoD2-full-acc", "SoD2-free-cheap"]
    L = ["# Select-or-Debate v2, real runs (Qwen2.5-7B, 2,300 test questions; exploratory)", "",
         f"Missing round-2 records: {dict(missing)}. Strict re-scoring disagreements with stored results: {chk}.", "",
         "| Method | strict accuracy | lenient accuracy [95% CI] | tokens/q | lenient Δ vs MAD [95% CI] | p |", "|---|---|---|---|---|---|"]
    for m in order:
        vs = np.array([R["strict"][m][k] for k in keys]); vl = np.array([R["lenient"][m][k] for k in keys])
        _, lo, hi = A.bootstrap_ci(vl); t = np.mean([T["lenient"][m][k] for k in keys])
        if m == "MAD":
            L.append(f"| {m} | {100*vs.mean():.1f} | {100*vl.mean():.1f} [{100*lo:.1f}, {100*hi:.1f}] | {t:.0f} | – | – |"); continue
        dd = A.paired_diff(vl, np.array([R["lenient"]["MAD"][k] for k in keys]))
        L.append(f"| {m} | {100*vs.mean():.1f} | {100*vl.mean():.1f} [{100*lo:.1f}, {100*hi:.1f}] | {t:.0f} | "
                 f"{100*dd['diff']:+.1f} [{100*dd['lo']:+.1f}, {100*dd['hi']:+.1f}] | {dd['mcnemar_p']:.2g} |")
    L += ["", "## Paired comparisons", "", "| Comparison | strict Δ [95% CI], p | lenient Δ [95% CI], p |", "|---|---|---|"]
    cmps = [("SoD2-full-acc", "MAD"), ("SoD2-free-cheap", "MAD"), ("SoD2-full-acc", "SoD-full-acc"), ("SoD2-free-cheap", "SoD-free-cheap"),
            ("SoD2-full-acc", "MAD-M2(S)"), ("SoD2-full-acc", "MAD-M2(O)"), ("SoD2-free-cheap", "SC-8"),
            ("SoD2-free-cheap", "Agreement gate"), ("SoD2-full-acc", "Agreement gate")]
    out_cmp = {}
    for a, b in cmps:
        cells = []
        for mode in ("strict", "lenient"):
            dd = A.paired_diff([R[mode][a][k] for k in keys], [R[mode][b][k] for k in keys])
            out_cmp[f"{a} vs {b} ({mode})"] = {"diff": 100 * dd["diff"], "ci": [100 * dd["lo"], 100 * dd["hi"]], "p": dd["mcnemar_p"]}
            cells.append(f"{100*dd['diff']:+.1f} [{100*dd['lo']:+.1f}, {100*dd['hi']:+.1f}], p = {dd['mcnemar_p']:.2g}")
        L.append(f"| {a} − {b} | " + " | ".join(cells) + " |")
    ds = sorted({strict_pool[k]["dataset"] for k in keys})
    L += ["", "## By dataset (lenient accuracy %)", "", "| Method | " + " | ".join(ds) + " |", "|---" * (1 + len(ds)) + "|"]
    for m in order:
        L.append(f"| {m} | " + " | ".join(f"{100*np.mean([R['lenient'][m][k] for k in keys if strict_pool[k]['dataset'] == d]):.1f}" for d in ds) + " |")
    L += ["", "## Paired, by question type (lenient grading)", "", "| Comparison | maths (1,567 q) | MMLU-Pro (733 q) |", "|---|---|---|"]
    groups = {"maths": [k for k in keys if strict_pool[k]["dataset"] != "mmlu_pro"], "mmlu": [k for k in keys if strict_pool[k]["dataset"] == "mmlu_pro"]}
    for a, b in [("SoD2-full-acc", "MAD"), ("SoD2-full-acc", "SoD-full-acc"), ("SoD2-free-cheap", "SoD-free-cheap"), ("SC-8", "MAD"),
                 ("SoD2-free-cheap", "SC-8")]:
        cells = []
        for g, ks in groups.items():
            dd = A.paired_diff([R["lenient"][a][k] for k in ks], [R["lenient"][b][k] for k in ks])
            out_cmp[f"{a} vs {b} ({g}, lenient)"] = {"diff": 100 * dd["diff"], "ci": [100 * dd["lo"], 100 * dd["hi"]], "p": dd["mcnemar_p"]}
            cells.append(f"{100*dd['diff']:+.1f} [{100*dd['lo']:+.1f}, {100*dd['hi']:+.1f}], p = {dd['mcnemar_p']:.2g}")
        L.append(f"| {a} − {b} | " + " | ".join(cells) + " |")
    for g, ks in groups.items():
        for n in ("SoD-full-acc", "SoD2-full-acc"):
            c = Counter(plans[n][k][0] for k in ks)
            L.append(f"- {n}, {g}: " + ", ".join(f"{a} {100*v/len(ks):.0f}%" for a, v in sorted(c.items())))
    acts = {n: dict(Counter(v[0] for v in plans[n].values())) for n in ("SoD2-full-acc", "SoD2-free-cheap")}
    L += ["", f"Actions on test: {acts}"]
    summ = {m: {"strict": 100 * np.mean([R["strict"][m][k] for k in keys]), "lenient": 100 * np.mean([R["lenient"][m][k] for k in keys]),
                "tok": float(np.mean([T["lenient"][m][k] for k in keys]))} for m in order}
    json.dump({"summary": summ, "cmp": out_cmp, "actions": acts}, open(out / "v2_real.json", "w"), indent=1)
    open(out / "v2_real.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__" and sys.argv[1] == "eval":
    evaluate_real(sys.argv[2], sys.argv[3])
