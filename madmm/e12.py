"""E12. Select-or-Debate's MMLU-Pro rule, retuned on more questions (pre-registered: notes/preregistration_e12.md).

Version 3 (Part 6) tuned its MMLU-Pro thresholds on 194 questions and lost 1.5 points to plain debate (MAD) on 400 fresh
MMLU-Pro questions. Here the same thresholds are tuned again, with the same grid, rule and frozen combiner, on those 194
plus 1,000 new MMLU-Pro questions, frozen, and then tested on 400 more new questions plus the 400 fresh questions of
version 3's test (which the new tuning never sees).

Order:
  python -m madmm.e12 select              -> results/e12/items.json; results/e12/jobs/tune_pool.jsonl, test_pool.jsonl
  python -m madmm.e12 madjobs tune|test   -> results/e12/jobs/<set>_mad.jsonl  (from results/e12/out/<set>_pool*.jsonl)
  python -m madmm.e12 tune                -> results/e12/policy.json, tune.md   (tuning set only; committed before any
                                                                                  test-set answer is generated)
  python -m madmm.e12 eval                -> results/e12/results.md, results.json
"""
import itertools
import json
import sys
from collections import Counter

import numpy as np

from madmm import analysis as A
from madmm import core
from madmm import e6_v3 as V3
from madmm import e8

ROOT = core.ROOT
E12 = ROOT / "results/e12"
JOBS = E12 / "jobs"
SEED = 2811
N = {"tune": 1000, "test": 400}


def items():
    return json.load(open(E12 / "items.json"))


def select():
    used = {core.qkey(d, it) for d, it in core.core_set()}
    used |= {f"{d}:{i}" for d, i in json.load(open(ROOT / "results/fresh/questions.json"))}
    used |= set(e8.items()) | set(json.load(open(ROOT / "results/e9/items.json")))
    data = {core.qkey("mmlu_pro", it): it for it in core.load_dataset("mmlu_pro")}
    free = sorted(k for k in data if k not in used)
    rng = np.random.RandomState(SEED)
    pick = [str(x) for x in rng.choice(free, N["tune"] + N["test"], replace=False)]
    out = {"tune": sorted(pick[:N["tune"]]), "test": sorted(pick[N["tune"]:])}
    JOBS.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(E12 / "items.json", "w"))
    for s, ks in out.items():
        e8.write_jobs(JOBS / f"{s}_pool.jsonl", [{"rid": f"pool|{k}", "prompt": core.cot_prompt(data[k]["query"]), "n": 8,
                                                 "max_tokens": 4096} for k in ks])
    print("free MMLU-Pro questions", len(free), {s: len(v) for s, v in out.items()})


def _data():
    return {core.qkey("mmlu_pro", it): it for it in core.load_dataset("mmlu_pro")}


def madjobs(which):
    data = _data(); ks = set(items()[which]); jobs = []
    for rec in A.iter_records(str(E12 / "out" / f"{which}_pool*.jsonl")):
        k = rec["rid"].split("|", 1)[1]
        if k not in ks or len(rec.get("samples", [])) < 3:
            continue
        parsed = [core.parse_response(s["text"], "mmlu_pro") for s in rec["samples"][:3]]
        jobs.append({"rid": f"mad|{k}", "prompt": core.debate_prompt(data[k]["query"], [core.memory_view(p) for p in parsed]),
                     "n": 3, "max_tokens": 4096})
    e8.write_jobs(JOBS / f"{which}_mad.jsonl", sorted(jobs, key=lambda j: j["rid"]))


def load(which):
    """qdata for one E12 set, from raw records. Questions missing a pool or MAD record are returned in `missing`."""
    data = _data()
    pool = {r["rid"].split("|", 1)[1]: r for r in A.iter_records(str(E12 / "out" / f"{which}_pool*.jsonl"))}
    mad = {r["rid"].split("|", 1)[1]: r for r in A.iter_records(str(E12 / "out" / f"{which}_mad*.jsonl"))}
    Q, missing = {}, []
    for k in items()[which]:
        if k in pool and len(pool[k].get("samples", [])) == 8 and mad.get(k, {}).get("samples"):
            Q[k] = V3.qdata("mmlu_pro", data[k], pool[k], mad[k])
        else:
            missing.append(k)
    return Q, missing


def load_v3_fresh():
    """The 400 fresh MMLU-Pro questions of version 3's test, from their raw records."""
    it_of = V3.fresh_items(ROOT / "results/fresh")
    mad = {r["rid"].split("|", 1)[1]: r for r in A.iter_records(str(ROOT / "results/fresh/out/mad*.jsonl"))}
    Q = {}
    for rec in A.iter_records(str(ROOT / "results/fresh/out/pool*.jsonl")):
        k = rec["rid"].split("|", 1)[1]; d, it = it_of[k]
        if d == "mmlu_pro" and k in mad:
            Q[k] = V3.qdata(d, it, rec, mad[k])
    return Q


def tune():
    _, model = V3.frozen()
    cal = {k: q for k, q in V3.existing("cal").items() if q["d"] == "mmlu_pro"}
    new, missing = load("tune")
    s = {k: q["s_stored"] for k, q in cal.items()} | {k: V3.score(q, model) for k, q in new.items()}
    Q = cal | new; ks = sorted(Q)
    mad_tok = np.mean([V3.baselines(Q[k])["MAD"][1] for k in ks]); mad_acc = np.mean([V3.baselines(Q[k])["MAD"][0] for k in ks])
    rows = []
    for vals in itertools.product(*V3.GRID3.values()):
        pol = dict(zip(V3.GRID3, vals))
        r = [V3.run(Q[k], s[k], pol) for k in ks]
        rows.append((float(np.mean([x[0] for x in r])), float(np.mean([x[1] for x in r])), pol, dict(Counter(x[2] for x in r))))
    ok = [r for r in rows if r[1] <= mad_tok]
    best = max(ok, key=lambda r: (round(r[0], 4), -r[1]))  # the version 3 rule: best accuracy at no more than MAD's cost
    old = json.load(open(ROOT / "results/e6v3/policy.json"))["policies"]["SoD3-acc"]["mmlu"]
    old_r = [V3.run(Q[k], s[k], old) for k in ks]
    json.dump({"policy": best[2], "old_policy": old, "n_tune": len(ks), "n_new": len(new), "missing": len(missing),
               "tune_acc": best[0], "tune_tok": best[1], "mad_acc": float(mad_acc), "mad_tok": float(mad_tok)},
              open(E12 / "policy.json", "w"), indent=1)
    L = ["# E12: MMLU-Pro thresholds retuned on more questions (frozen before any test-set answer)", "",
         f"{len(ks)} tuning questions: {len(cal)} from version 3's tuning split and {len(new)} new ({len(missing)} new ones missing a record). "
         "Same grid, rule (best accuracy at no more than MAD's cost; ties to the cheaper) and frozen combiner as version 3. Lenient grading.", "",
         "| Policy | thresholds | accuracy | tokens/q | actions |", "|---|---|---|---|---|",
         f"| MAD | – | {100*mad_acc:.1f} | {mad_tok:.0f} | debate 100% |",
         f"| version 3 (tuned on 194) | {old} | {100*np.mean([x[0] for x in old_r]):.1f} | {np.mean([x[1] for x in old_r]):.0f} | {dict(Counter(x[2] for x in old_r))} |",
         f"| retuned (frozen) | {best[2]} | {100*best[0]:.1f} | {best[1]:.0f} | {best[3]} |", "",
         "Top 5 policies within the budget:", ""]
    L += [f"- {r[2]}: {100*r[0]:.1f}% at {r[1]:.0f} tok/q" for r in sorted(ok, key=lambda r: (-round(r[0], 4), r[1]))[:5]]
    open(E12 / "tune.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def evaluate():
    _, model = V3.frozen()
    pol = json.load(open(E12 / "policy.json")); new_p, old_p = pol["policy"], pol["old_policy"]
    test, missing = load("test"); v3f = load_v3_fresh()
    Q = test | v3f; keys = sorted(Q); src = {k: ("new" if k in test else "v3 fresh") for k in keys}
    s = {k: V3.score(q, model) for k, q in Q.items()}
    res = {"Retuned": {k: V3.run(Q[k], s[k], new_p) for k in keys}, "Version 3": {k: V3.run(Q[k], s[k], old_p) for k in keys}}
    for k in keys:
        for m, v in V3.baselines(Q[k]).items():
            res.setdefault(m, {})[k] = (v[0], v[1], m)
    for k in keys:  # strict grading too
        res.setdefault("Retuned (strict)", {})[k] = V3.run(Q[k], s[k], new_p, g="raw")
        res.setdefault("MAD (strict)", {})[k] = (core.grade(A.vote_answer([{"answer": a} for a in Q[k]["mad"]["raw"]], "mmlu_pro"),
                                                           Q[k]["gold"], "mmlu_pro"), 0, "")
    acc = lambda m, ks: np.array([res[m][k][0] for k in ks], float)  # noqa: E731
    L = ["# E12: retuned MMLU-Pro rule on test questions (pre-registered)", "",
         f"Test: {sum(v == 'new' for v in src.values())} new MMLU-Pro questions ({len(missing)} missing a record, dropped) and "
         f"{sum(v == 'v3 fresh' for v in src.values())} fresh questions from version 3's test. Lenient grading. Policy frozen in results/e12/policy.json.", "",
         "| Method | all test | new 400 | version 3's fresh 400 | tokens/q | actions |", "|---|---|---|---|---|---|"]
    out = {"n": len(keys), "missing": len(missing), "acc": {}, "tok": {}}
    for m in ("MAD", "SC-8", "Agreement gate", "Version 3", "Retuned"):
        a = acc(m, keys); t = float(np.mean([res[m][k][1] for k in keys]))
        parts = [100 * acc(m, [k for k in keys if src[k] == g]).mean() for g in ("new", "v3 fresh")]
        acts = Counter(res[m][k][2] for k in keys)
        out["acc"][m] = 100 * a.mean(); out["tok"][m] = t
        L.append(f"| {m} | {100*a.mean():.1f} | {parts[0]:.1f} | {parts[1]:.1f} | {t:,.0f} | "
                 + ", ".join(f"{x} {100*c/len(keys):.0f}%" for x, c in sorted(acts.items())) + " |")
    tests = {}
    for name, a, b in (("H1: retuned − MAD", "Retuned", "MAD"), ("H2: retuned − version 3", "Retuned", "Version 3"),
                       ("H3: retuned − SC-8", "Retuned", "SC-8")):
        dd = A.paired_diff(acc(a, keys), acc(b, keys))
        tests[name] = {"diff": 100 * dd["diff"], "ci": [100 * dd["lo"], 100 * dd["hi"]], "p": dd["mcnemar_p"]}
    hp = A.holm({n: tests[n]["p"] for n in ("H2: retuned − version 3", "H3: retuned − SC-8")})  # Holm over the two secondary tests
    for n, v in hp.items():
        tests[n]["holm"] = v
    tests["H1: retuned − MAD"]["noninferior_2pt"] = tests["H1: retuned − MAD"]["ci"][0] > -2.0
    tests["H1: retuned − MAD"]["tok_saving_pct"] = 100 * (1 - out["tok"]["Retuned"] / out["tok"]["MAD"])
    dd = A.paired_diff(acc("Retuned (strict)", keys), acc("MAD (strict)", keys))
    tests["retuned − MAD, strict grading"] = {"diff": 100 * dd["diff"], "ci": [100 * dd["lo"], 100 * dd["hi"]], "p": dd["mcnemar_p"]}
    L += ["", "## Pre-registered comparisons (paired bootstrap 95% CI; McNemar p)", "", "| Comparison | points [95% CI] | p |", "|---|---|---|"]
    L += [f"| {n} | {t['diff']:+.1f} [{t['ci'][0]:+.1f}, {t['ci'][1]:+.1f}] | {t['p']:.2g} |" for n, t in tests.items()]
    h1 = tests["H1: retuned − MAD"]
    L += ["", f"H1 (non-inferiority, margin 2 points): lower bound {h1['ci'][0]:+.1f} → "
          f"{'holds' if h1['noninferior_2pt'] else 'not shown'}; tokens {h1['tok_saving_pct']:.0f}% below MAD."]
    out["tests"] = tests
    json.dump(out, open(E12 / "results.json", "w"), indent=1)
    open(E12 / "results.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"select": select, "tune": tune, "eval": evaluate}.get(cmd, lambda: None)()
    if cmd == "madjobs":
        madjobs(sys.argv[2])
