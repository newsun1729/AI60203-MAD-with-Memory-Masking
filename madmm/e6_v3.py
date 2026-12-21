"""Select-or-Debate v3: thresholds per question type, tuned on real outcomes; confirmed on fresh questions.

Version 2 showed that skipping debate pays on maths but not on MMLU-Pro, and that the fitted surface (pooled
over datasets) could not see it. v3 therefore:
  - uses the v2 'free + verifier' combiner unchanged (lenient MMLU-Pro labels, trained on cal);
  - keeps only actions whose outcome is real on cal: stop, select, resolve (3 fresh samples), debate with all
    three answers (= the MAD run), final answer = score-weighted vote over both rounds;
  - tunes thresholds separately for maths and MMLU-Pro on the 567 cal questions, using real outcomes
    (no surface), under lenient grading;
  - is frozen (results/e6v3/policy.json) before any fresh question is generated, then tested once on
    600 MATH + 400 MMLU-Pro questions never used in this project (notes/preregistration_v3.md).

python -m madmm.e6_v3 tune results/e6v3                 per-type grid on cal, freeze policy
python -m madmm.e6_v3 old results/e6v3                  frozen policy on the old test split (third look)
python -m madmm.e6_v3 fresh results/fresh               pick fresh questions, write pool jobs
python -m madmm.e6_v3 madjobs results/fresh <pool.jsonl>   MAD round-2 jobs and verifier jobs for fresh questions
python -m madmm.e6_v3 evalfresh results/fresh <pool.jsonl> <mad.jsonl> <prm.jsonl>
"""
import itertools
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from madmm import analysis as A
from madmm import core
from madmm import e6_policy as P
from madmm import e6_v2 as V2
from madmm.e6_eval import toks, wvote
from madmm.mmlu_lenient import fix
from madmm.prm import steps_of

ROOT = core.ROOT
GRID3 = {"t_stop": [None, 0.5, 0.6, 0.7, 0.8, 0.9], "t_sel": [None, 0.6, 0.7, 0.8, 0.9, 0.95],
         "t_res": [None, 0.1, 0.2, 0.3, 0.4]}
BUDGETS = {"SoD3-acc": 1.0}  # a 60% budget is infeasible on maths: round 1 + verifier alone exceeds it
FRESH_N = {"math": 600, "mmlu_pro": 400}
FRESH_SEED = 2611


def qtype(d):
    return "mmlu" if d == "mmlu_pro" else "maths"


# ---------------------------------------------------------------- per-question data from raw records
def qdata(d, it, prec, mrec, prm=None):
    """Everything a policy needs for one question, from the raw pool and MAD records.
    Answers under both gradings ('raw' = official, 'len' = lenient MMLU-Pro mapping)."""
    S = []
    for s in prec["samples"]:
        p = core.parse_response(s["text"], d)
        raw = p["answer"]
        len_ = fix(raw, s["text"], it["query"])[0] if d == "mmlu_pro" else raw
        row = A.signals_from_sample(s)
        row.update(raw=raw, len=len_, tok=prec["n_in"] + s["n_out"], neg_len=-float(s["n_out"]))
        S.append(row)
    mad = {"raw": [], "len": []}
    for s in (mrec or {}).get("samples", []):
        a = core.parse_response(s["text"], d)["answer"]
        mad["raw"].append(a)
        mad["len"].append(fix(a, s["text"], it["query"])[0] if d == "mmlu_pro" else a)
    return {"d": d, "gold": it["answer"], "S": S, "mad": mad, "mad_tok": toks(mrec) if mrec else 0, "prm": prm or {}}


def features(q):
    """v2 'free + verifier' features for agents 0-2 (lenient answers for agreement)."""
    d = q["d"]; ag = []
    canons = [core.canon(s["len"], d) if s["len"] not in ("", None) else None for s in q["S"][:3]]
    for i, s in enumerate(q["S"][:3]):
        a = {c: s.get(c, np.nan) for c in ("repo_ppl", "mean_lp", "mean_conf", "lowest_group_conf", "tail_conf",
                                            "bottom10_conf", "neg_len")}
        a["agree3"] = sum(canons[j] == canons[i] and canons[i] is not None for j in range(3) if j != i) / 2
        a["prm"], a["prm_last"] = q["prm"].get(i, (np.nan, np.nan))
        ag.append(a)
    return ag


def score(q, model):
    cols, med, sc, m = model
    return m.predict_proba(sc.transform(P.feats(features(q), cols, med)))[:, 1]


def run(q, s, pol, g="len"):
    """-> (correct, tokens, action) for one question under policy `pol`, grading g."""
    d = q["d"]; S = q["S"]; A3 = [x[g] for x in S[:3]]
    agree = len({core.canon(a, d) for a in A3}) == 1 and A3[0] not in ("", None)
    best = int(np.argmax(s)); tok = sum(x["tok"] for x in S[:3])
    if d != "mmlu_pro":
        tok += sum(x["tok"] for x in S[:3])  # verifier reads the three answers (prefill)
    if pol["t_stop"] is not None and agree and s[best] >= pol["t_stop"]:
        return core.grade(A3[best], q["gold"], d), tok, "stop"
    if pol["t_sel"] is not None and s[best] >= pol["t_sel"]:
        return core.grade(A3[best], q["gold"], d), tok, "select"
    w = list(s) + [float(np.mean(s))] * 3
    if pol["t_res"] is not None and s[best] < pol["t_res"]:
        ans = wvote(A3 + [x[g] for x in S[3:6]], w, d)
        return core.grade(ans, q["gold"], d), tok + sum(x["tok"] for x in S[3:6]), "resolve"
    ans = wvote(A3 + q["mad"][g], list(s) + [float(np.mean(s))] * len(q["mad"][g]), d)
    return core.grade(ans, q["gold"], d), tok + q["mad_tok"], "debate"


def baselines(q, g="len"):
    d = q["d"]; S = q["S"]; r1 = sum(x["tok"] for x in S[:3])
    vote = lambda a: A.vote_answer([{"answer": x} for x in a], d) if a else ""  # noqa: E731
    mad = core.grade(vote(q["mad"][g]), q["gold"], d)
    A3 = [x[g] for x in S[:3]]
    agree = len({core.canon(a, d) for a in A3}) == 1 and A3[0] not in ("", None)
    return {"MAD": (mad, r1 + q["mad_tok"]),
            "SC-8": (core.grade(vote([x[g] for x in S]), q["gold"], d), sum(x["tok"] for x in S)),
            "Agreement gate": ((core.grade(A3[0], q["gold"], d), r1) if agree else (mad, r1 + q["mad_tok"]))}


# ---------------------------------------------------------------- loading the existing project data
def existing(split):
    """qdata for core-set questions of one split, with v2 scores (cal: out-of-fold) and verifier scores."""
    ibk = A.items_by_key()
    pool = {r["rid"].split("|", 1)[1]: r for r in A.iter_records(str(ROOT / "results/main/pool/*.jsonl"))}
    mad = {r["rid"].split("|", 1)[1]: r for r in A.iter_records(str(ROOT / "results/main/mad/*.jsonl"))}
    prm = {}
    for line in open(ROOT / "results/e5/prm.jsonl"):
        r = json.loads(line); _, k, i = r["rid"].split("|")
        if r["step_p"]:
            prm.setdefault(k, {})[int(i)] = (min(r["step_p"]), r["step_p"][-1])
    sc2 = json.load(open(ROOT / "results/e6v2/scores.json"))
    out = {}
    for k, rec in pool.items():
        if core.split_of(k) != split:
            continue
        d, it = ibk[k]
        q = qdata(d, it, rec, mad.get(k), prm.get(k))
        q["s_stored"] = [a["s_v2free"] for a in sc2[k]]
        out[k] = q
    return out


def get_model():
    """Re-train the v2 'free + verifier' combiner exactly as in v2 (deterministic) and keep the fitted model."""
    pool = V2.lenient_pool(); Q = V2.questions(pool)
    keep = dict(V2.COMB); V2.COMB.clear(); V2.COMB["v2free"] = keep["v2free"]
    V2.train(Q); V2.COMB.clear(); V2.COMB.update(keep)
    return V2.MODELS["v2free"]


def summarize(Qs, s_of, pols):
    res = {}
    for name, pol in pols.items():
        rr = {k: run(q, s_of(k), pol[qtype(q["d"])]) for k, q in Qs.items()}
        res[name] = rr
    for k, q in Qs.items():
        for m, v in baselines(q).items():
            res.setdefault(m, {})[k] = (v[0], v[1], m)
    return res


def table(res, keys, title, primary=("SoD3-acc", "MAD")):
    L = [f"## {title}", "", "| Method | accuracy (lenient) | tokens/q | Δ vs MAD [95% CI] | p |", "|---|---|---|---|---|"]
    mad = np.array([res["MAD"][k][0] for k in keys])
    for m in ("MAD", "SC-8", "Agreement gate", "SoD3-acc"):
        v = np.array([res[m][k][0] for k in keys]); t = np.mean([res[m][k][1] for k in keys])
        if m == "MAD":
            L.append(f"| {m} | {100*v.mean():.1f} | {t:.0f} | – | – |"); continue
        dd = A.paired_diff(v, mad)
        L.append(f"| {m} | {100*v.mean():.1f} | {t:.0f} | {100*dd['diff']:+.1f} [{100*dd['lo']:+.1f}, {100*dd['hi']:+.1f}] | {dd['mcnemar_p']:.2g} |")
    for m in ("SoD3-acc",):
        L.append(f"- {m} actions: " + ", ".join(f"{a} {100*c/len(keys):.0f}%" for a, c in sorted(Counter(res[m][k][2] for k in keys).items())))
    return L


# ---------------------------------------------------------------- commands
def tune(out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    model = get_model()
    cal = existing("cal"); test = existing("test")
    # the feature pipeline from raw records must reproduce the stored v2 test scores exactly
    dev = max(abs(a - b) for q in test.values() for a, b in zip(score(q, model), q["s_stored"]))
    L = ["# Select-or-Debate v3: per-type thresholds tuned on real cal outcomes (frozen before fresh data)", "",
         f"Combiner: v2 'free + verifier', lenient labels. Feature pipeline check: max |recomputed − stored| test score = {dev:.2e}.", ""]
    assert dev < 1e-6, dev
    chosen = {n: {} for n in BUDGETS}
    for t in ("maths", "mmlu"):
        ks = [k for k, q in cal.items() if qtype(q["d"]) == t]
        mad_tok = np.mean([baselines(cal[k])["MAD"][1] for k in ks])
        mad_acc = np.mean([baselines(cal[k])["MAD"][0] for k in ks])
        rows = []
        for vals in itertools.product(*GRID3.values()):
            pol = dict(zip(GRID3, vals))
            r = [run(cal[k], cal[k]["s_stored"], pol) for k in ks]
            rows.append((float(np.mean([x[0] for x in r])), float(np.mean([x[1] for x in r])), pol,
                         dict(Counter(x[2] for x in r))))
        L += [f"## {t}: {len(ks)} cal questions; MAD {100*mad_acc:.1f}% at {mad_tok:.0f} tok/q; cheapest policy {min(r[1] for r in rows):.0f} tok/q", "",
              "| Policy | thresholds | cal acc | cal tok/q | actions on cal |", "|---|---|---|---|---|"]
        for name, b in BUDGETS.items():
            ok = [r for r in rows if r[1] <= b * mad_tok]
            best = max(ok, key=lambda r: (round(r[0], 4), -r[1]))
            chosen[name][t] = best[2]
            L.append(f"| {name} | {best[2]} | {100*best[0]:.1f} | {best[1]:.0f} | {best[3]} |")
        L.append("")
    pickle.dump(model, open(out / "combiner.pkl", "wb"))
    json.dump({"policies": chosen, "grid": GRID3, "budgets": BUDGETS, "combiner": "results/e6v3/combiner.pkl (v2free)"},
              open(out / "policy.json", "w"), indent=1)
    open(out / "tune.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def frozen(out_dir="results/e6v3"):
    pol = json.load(open(ROOT / out_dir / "policy.json"))["policies"]
    return pol, pickle.load(open(ROOT / out_dir / "combiner.pkl", "rb"))


def old(out_dir):
    pols, model = frozen(out_dir)
    test = existing("test")
    res = summarize(test, lambda k: test[k]["s_stored"], pols)
    keys = sorted(test)
    L = ["# Select-or-Debate v3 on the old test split (2,300 questions; third look at this split)", ""]
    L += table(res, keys, "All test questions")
    for t in ("maths", "mmlu"):
        L += [""] + table(res, [k for k in keys if qtype(test[k]["d"]) == t], f"{t} only")
    open(Path(out_dir) / "old_test.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def fresh(out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    used = {core.qkey(d, it) for d, it in core.core_set()}
    rng = np.random.RandomState(FRESH_SEED)
    qs = []
    for d, n in FRESH_N.items():
        rest = [it for it in core.load_dataset(d) if core.qkey(d, it) not in used]
        idx = sorted(rng.choice(len(rest), size=n, replace=False))
        qs += [(d, rest[i]["id"]) for i in idx]
    json.dump(qs, open(out / "questions.json", "w"))
    items = {d: {it["id"]: it for it in core.load_dataset(d)} for d in FRESH_N}
    with open(out / "pool_jobs.jsonl", "w") as f:
        for d, i in qs:
            it = items[d][i]
            f.write(json.dumps({"rid": f"pool|{core.qkey(d, it)}", "prompt": core.cot_prompt(it["query"]), "n": 8,
                                "max_tokens": 4096}) + "\n")
    print(len(qs), "fresh questions;", Counter(d for d, _ in qs))


def fresh_items(out_dir):
    qs = json.load(open(Path(out_dir) / "questions.json"))
    items = {d: {it["id"]: it for it in core.load_dataset(d)} for d in FRESH_N}
    return {core.qkey(d, items[d][i]): (d, items[d][i]) for d, i in qs}


def madjobs(out_dir, pool_path):
    it_of = fresh_items(out_dir); n_mad = n_prm = 0
    with open(Path(out_dir) / "mad_jobs.jsonl", "w") as fm, open(Path(out_dir) / "prm_jobs.jsonl", "w") as fp:
        for rec in A.iter_records(pool_path):
            k = rec["rid"].split("|", 1)[1]; d, it = it_of[k]
            parsed = [core.parse_response(s["text"], d) for s in rec["samples"][:3]]
            fm.write(json.dumps({"rid": f"mad|{k}", "prompt": core.debate_prompt(it["query"], [core.memory_view(p) for p in parsed]),
                                 "n": 3, "max_tokens": 4096}) + "\n"); n_mad += 1
            if d != "mmlu_pro":
                for i, p in enumerate(parsed):
                    fp.write(json.dumps({"rid": f"prm|{k}|{i}", "query": it["query"], "steps": steps_of(p["think"], p["answer"])}) + "\n")
                    n_prm += 1
    print("mad jobs", n_mad, "prm jobs", n_prm)


def evalfresh(out_dir, pool_path, mad_path, prm_path):
    pols, model = frozen()
    it_of = fresh_items(out_dir)
    mad = {r["rid"].split("|", 1)[1]: r for r in A.iter_records(mad_path)}
    prm = {}
    for r in A.iter_records(prm_path):
        _, k, i = r["rid"].split("|")
        if r["step_p"]:
            prm.setdefault(k, {})[int(i)] = (min(r["step_p"]), r["step_p"][-1])
    Q = {}
    for rec in A.iter_records(pool_path):
        k = rec["rid"].split("|", 1)[1]; d, it = it_of[k]
        Q[k] = qdata(d, it, rec, mad.get(k), prm.get(k))
    miss = {"pool": len(it_of) - len(Q), "mad": sum(k not in mad for k in Q),
            "prm": sum(len(prm.get(k, {})) < 3 for k, q in Q.items() if q["d"] != "mmlu_pro")}
    drop = [k for k, q in Q.items() if k not in mad or (q["d"] != "mmlu_pro" and len(prm.get(k, {})) < 3)]
    for k in drop:  # pre-registered: a question missing any record is dropped from every method
        del Q[k]
    miss["dropped"] = len(drop)
    scores = {k: score(q, model) for k, q in Q.items()}
    res = summarize(Q, lambda k: scores[k], pols)
    keys = sorted(Q)
    L = ["# Select-or-Debate v3 on fresh questions (pre-registered confirmation)", "",
         f"{len(Q)} questions never used before in this project: {dict(Counter(q['d'] for q in Q.values()))}. Missing: {miss}.",
         "Policy and combiner frozen in results/e6v3/policy.json before these questions were generated "
         "(notes/preregistration_v3.md). Lenient MMLU-Pro grading is primary.", ""]
    L += table(res, keys, "All fresh questions (primary: SoD3-acc − MAD)")
    for d in FRESH_N:
        L += [""] + table(res, [k for k in keys if Q[k]["d"] == d], f"{d} only")
    # pre-registered secondary comparisons, Holm over 3
    sec = {"SoD3-acc − MAD, MATH": ("SoD3-acc", "MAD", "math"), "SoD3-acc − MAD, MMLU-Pro": ("SoD3-acc", "MAD", "mmlu_pro"),
           "SoD3-acc − SC-8, all": ("SoD3-acc", "SC-8", None)}
    dd = {n: A.paired_diff([res[a][k][0] for k in keys if g is None or Q[k]["d"] == g],
                           [res[b][k][0] for k in keys if g is None or Q[k]["d"] == g]) for n, (a, b, g) in sec.items()}
    hp = A.holm({n: x["mcnemar_p"] for n, x in dd.items()})
    L += ["", "## Pre-registered secondary comparisons (Holm over 3)", "", "| Comparison | Δ [95% CI] | p | Holm p |", "|---|---|---|---|"]
    for n, x in dd.items():
        L.append(f"| {n} | {100*x['diff']:+.1f} [{100*x['lo']:+.1f}, {100*x['hi']:+.1f}] | {x['mcnemar_p']:.2g} | {hp[n]:.2g} |")
    # addendum A1-A3 (written before any fresh output was read), Holm over 3
    res["SoD3 maths + MAD on MMLU-Pro"] = {k: (res["SoD3-acc"][k] if Q[k]["d"] != "mmlu_pro" else res["MAD"][k]) for k in keys}
    add = {"A1: SoD3 maths + MAD on MMLU-Pro − MAD, all": ("SoD3 maths + MAD on MMLU-Pro", "MAD", None),
           "A2: MAD − SC-8, MMLU-Pro": ("MAD", "SC-8", "mmlu_pro"), "A3: MAD − SC-8, MATH": ("MAD", "SC-8", "math")}
    da = {n: A.paired_diff([res[a][k][0] for k in keys if g is None or Q[k]["d"] == g],
                           [res[b][k][0] for k in keys if g is None or Q[k]["d"] == g]) for n, (a, b, g) in add.items()}
    ha = A.holm({n: x["mcnemar_p"] for n, x in da.items()})
    L += ["", "## Addendum comparisons A1-A3 (Holm over 3)", "", "| Comparison | Δ [95% CI] | p | Holm p |", "|---|---|---|---|"]
    for n, x in da.items():
        L.append(f"| {n} | {100*x['diff']:+.1f} [{100*x['lo']:+.1f}, {100*x['hi']:+.1f}] | {x['mcnemar_p']:.2g} | {ha[n]:.2g} |")
    t1 = np.mean([res["SoD3 maths + MAD on MMLU-Pro"][k][1] for k in keys])
    L.append(f"- SoD3 maths + MAD on MMLU-Pro: {100*np.mean([res['SoD3 maths + MAD on MMLU-Pro'][k][0] for k in keys]):.1f}% at {t1:.0f} tok/q")
    # strict grading (secondary)
    L += ["", "## Official (strict) grading, for reference", ""]
    for m in ("MAD", "SC-8", "SoD3-acc"):
        if m.startswith("SoD3"):
            v = [run(Q[k], scores[k], pols[m][qtype(Q[k]["d"])], g="raw")[0] for k in keys]
        else:
            v = [baselines(Q[k], g="raw")[m][0] for k in keys]
        L.append(f"- {m}: {100*np.mean(v):.1f}%")
    json.dump({m: {k: list(v) for k, v in r.items()} for m, r in res.items()}, open(Path(out_dir) / "fresh_perq.json", "w"))
    open(Path(out_dir) / "fresh_results.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"tune": lambda: tune(sys.argv[2]), "old": lambda: old(sys.argv[2]), "fresh": lambda: fresh(sys.argv[2]),
     "madjobs": lambda: madjobs(sys.argv[2], sys.argv[3]),
     "evalfresh": lambda: evalfresh(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])}[cmd]()
