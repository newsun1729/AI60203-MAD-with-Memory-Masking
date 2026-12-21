"""Does Select-or-Debate transfer to a second model family without retuning?
The free combiner (log-prob signals + agreement; Llama has no P(True)/program runs) and the policy thresholds are
frozen from Qwen's cal split and applied unchanged to Llama-3.1-8B on all its 499 questions.

python -m madmm.llama_transfer offline <out_dir>            # detector transfer, policy actions, jobs for new contexts
python -m madmm.llama_transfer eval <out_dir> <sod_glob>     # real accuracy/tokens once the new contexts have run
"""
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

from madmm import analysis as A
from madmm import core
from madmm.e5_detectors import auroc, within_auroc
from madmm.e6_eval import ans_list, toks, wvote
from madmm.e6_policy import FREE, decide, feats

ROOT = core.ROOT
LL = ROOT / "results/llama"
POLS = ("SoD-free-cheap", "SoD-free-acc")


def load_q():
    pool = A.load_pool(str(LL / "pool/*.jsonl"), keep_text=True)
    Q = {}
    for k, P in pool.items():
        S = P["samples"]
        ag = []
        for i in range(3):
            a = {c: S[i].get(c) for c in FREE if c in S[i]}
            a.update(canon=S[i]["canon"], y=float(S[i]["correct"] == 1), neg_len=-float(S[i]["n_out"]),
                     n_out=S[i]["n_out"], n_in=S[i]["n_in"])
            ag.append(a)
        for i, a in enumerate(ag):
            a["agree3"] = sum(ag[j]["canon"] == a["canon"] and a["canon"] is not None for j in range(3) if j != i) / 2
        Q[k] = {"key": k, "ds": P["dataset"], "split": core.split_of(k), "agents": ag, "pool": P}
    return Q


def score(Q, comb, name="s_free"):
    co = np.array(comb["coef"][0]); mu = np.array(comb["mean"]); sd = np.array(comb["scale"]); med = np.array(comb["med"])
    for q in Q.values():
        X = (feats(q["agents"], comb["cols"], med) - mu) / sd
        for a, z in zip(q["agents"], X @ co + comb["intercept"][0]):
            a[name] = float(1 / (1 + np.exp(-z)))


def quantile_map(Q):
    """Label-free adaptation: map each Llama log-prob feature onto Qwen's cal distribution by rank (uses Llama's
    unlabeled feature values only). agree3 is already on a common scale."""
    from madmm.e6_policy import load_questions
    ref = [a for q in load_questions().values() if q["split"] == "cal" for a in q["agents"]]
    A_ = [a for q in Q.values() for a in q["agents"]]
    for f in FREE:
        if f == "agree3":
            continue
        v = np.array([a[f] for a in A_], float); w = np.array([a[f] for a in ref], float)
        r = (np.argsort(np.argsort(v)) + 0.5) / len(v)
        for a, x in zip(A_, np.quantile(w[np.isfinite(w)], r)):
            a["raw_" + f] = a[f]; a[f] = float(x)


def refit(Q):
    """In-family reference: the same combiner refit on Llama itself, 5-fold cross-fitted by question
    (Llama's 499 questions all lie in the test split, so there is no Llama cal split)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    qs = sorted(Q); fold = dict(zip(qs, np.random.default_rng(0).permutation(len(qs)) % 5))
    for f in range(5):
        tr = [Q[k] for k in qs if fold[k] != f]; te = [Q[k] for k in qs if fold[k] == f]
        med = np.nanmedian(np.array([[a.get(c, np.nan) for c in FREE] for q in tr for a in q["agents"]], float), 0)
        X = np.vstack([feats(q["agents"], FREE, med) for q in tr]); y = np.array([a["y"] for q in tr for a in q["agents"]])
        sc = StandardScaler().fit(X); m = LogisticRegression(C=0.5, max_iter=5000).fit(sc.transform(X), y)
        for q in te:
            for a, p in zip(q["agents"], m.predict_proba(sc.transform(feats(q["agents"], FREE, med)))[:, 1]):
                a["s_refit"] = float(p)


def offline(out):
    os.makedirs(out, exist_ok=True)
    P = json.load(open(ROOT / "results/e6/e6_policies.json"))
    Q = load_q(); score(Q, P["combiners"]["free"], "s_raw"); refit(Q)
    quantile_map(Q); score(Q, P["combiners"]["free"])  # s_free = frozen combiner on quantile-mapped features
    L = ["# Llama-3.1-8B transfer of Select-or-Debate (free combiner and thresholds frozen from Qwen)", "",
         f"{len(Q)} questions ({Counter(q['split'] for q in Q.values())['test']} in the test split). "
         "Agents = pool samples 0-2.", "", "## Detector transfer (first-round answers)", "",
         "| Score | pooled AUROC (all) | within-question AUROC (all) | pooled AUROC (test) | within-q AUROC (test) |", "|---|---|---|---|---|"]
    rows = [(q, a) for q in Q.values() for a in q["agents"]]
    te = [(q, a) for q, a in rows if q["split"] == "test"]
    for nm, f in [("Qwen combiner, frozen, raw features", "s_raw"), ("Qwen combiner, frozen, quantile-mapped features", "s_free"), ("Llama-refit combiner (5-fold cross-fit)", "s_refit"),
                  ("agreement among 3", "agree3"), ("mean_conf", "raw_mean_conf"), ("repo_ppl", "raw_repo_ppl"), ("mean_lp", "raw_mean_lp")]:
        cells = []
        for R in (rows, te):
            R2 = [(q, a) for q, a in R if a.get(f) is not None and np.isfinite(a[f])]
            if not R2:
                cells += ["–", "–"]; continue
            s = np.array([a[f] for _, a in R2]); y = np.array([a["y"] for _, a in R2]); g = [q["key"] for q, _ in R2]
            cells += [f"{auroc(s, y):.3f}", f"{within_auroc(s, y, g)[0]:.3f}"]
        L.append(f"| {nm} | " + " | ".join(cells) + " |")
    y = np.array([a["y"] for _, a in rows]); L.append("")
    for nm, f in (("raw", "s_raw"), ("quantile-mapped", "s_free")):
        s = np.array([a[f] for _, a in rows])
        L.append(f"Calibration of the frozen combiner on Llama, {nm}: mean score {s.mean():.3f} vs accuracy {y.mean():.3f}; accuracy by score bin "
                 + ", ".join(f"[{lo:.1f},{hi:.1f}): {y[(s >= lo) & (s < hi)].mean():.2f} (n={((s >= lo) & (s < hi)).sum()})"
                             for lo, hi in [(0, .3), (.3, .6), (.6, .8), (.8, 1.01)] if ((s >= lo) & (s < hi)).any()) + "  ")
    L += ["", "Policies below use the quantile-mapped scores (the transfer method, fixed before any policy result).", ""]
    # actions + jobs
    jobs, plan = {}, defaultdict(dict)
    for name in POLS:
        pol = P["chosen"][name]["pol"]
        for k, q in Q.items():
            act, arg = decide(q, pol); plan[name][k] = [act, arg]
            if act == "debate" and arg and arg != [0, 1, 2]:
                rid = f"sod|{k}|{''.join(map(str, arg))}"
                if rid not in jobs:
                    Sm = q["pool"]["samples"]
                    jobs[rid] = {"rid": rid, "prompt": core.debate_prompt(q["pool"]["query"], [core.memory_view(Sm[i]) for i in arg]),
                                 "n": 3, "max_tokens": 4096}
        L.append(f"{name} {pol}: actions " + ", ".join(f"{a} {100*c/len(Q):.0f}%" for a, c in
                                                        Counter(v[0] for v in plan[name].values()).most_common()))
    L.append(f"\nNew round-2 contexts needed: {len(jobs)}")
    with open(f"{out}/sod_jobs.jsonl", "w") as f:
        for j in jobs.values():
            f.write(json.dumps(j) + "\n")
    json.dump(plan, open(f"{out}/sod_plan.json", "w"))
    json.dump({k: [[a["s_free"], a.get("s_refit"), a["s_raw"]] for a in q["agents"]] for k, q in Q.items()}, open(f"{out}/sod_scores.json", "w"))
    open(f"{out}/llama_transfer_offline.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def evaluate(out, glob_):
    plan = json.load(open(f"{out}/sod_plan.json")); scores = json.load(open(f"{out}/sod_scores.json"))
    per = json.load(open(LL / "e2_per_question.json"))
    Q = load_q()
    recs = {r["rid"]: r for r in A.iter_records(glob_)}
    for r in A.iter_records(str(LL / "mad/*.jsonl")):
        recs[r["rid"]] = r
    keys = sorted(Q); res = defaultdict(dict); tok = defaultdict(dict); missing = Counter()
    base = [m for m in ("MAD", "MAD-M2(S)", "MAD-M2(O)", "SC-8", "CoT-SC", "CW-vote(6)", "Vote-R1(3)", "CoT") if m in per[keys[0]]]
    for k in keys:
        q = Q[k]; d = q["ds"]; gold = q["pool"]["gold"]; S = q["pool"]["samples"]
        r1 = sum(s["n_in"] + s["n_out"] for s in S[:3]); r1a = [s["answer"] for s in S[:3]]
        for m in base:
            res[m][k], tok[m][k] = per[k][m]
        for name in POLS:
            act, arg = plan[name][k]; w1 = [scores[k][i][0] for i in range(3)]; cost = r1
            if act in ("stop", "select"):
                a = S[arg]["answer"]
            elif act == "resolve":
                a = wvote(r1a + [s["answer"] for s in S[3:6]], w1 + [np.mean(w1)] * 3, d)
                cost += sum(s["n_in"] + s["n_out"] for s in S[3:6])
            else:
                rid = f"mad|{k}" if arg == [0, 1, 2] else f"sod|{k}|{''.join(map(str, arg))}"
                rec = recs.get(rid)
                if not rec:
                    missing[name] += 1
                a2 = ans_list(rec, d)
                a = wvote(r1a + a2, w1 + [np.mean([w1[i] for i in arg]) if arg else np.mean(w1)] * len(a2), d)
                cost += toks(rec)
            res[name][k] = core.grade(a, gold, d); tok[name][k] = cost
    L = ["# Llama-3.1-8B: Select-or-Debate with Qwen-tuned combiner and thresholds (real runs)", "",
         f"All {len(keys)} questions (nothing tuned on Llama). Missing round-2 records: {dict(missing)}", "",
         "| Method | accuracy % [95% CI] | tokens/q | Δ vs MAD (pp) [95% CI] | McNemar p |", "|---|---|---|---|---|"]
    mad = np.array([res["MAD"][k] for k in keys])
    for m in base + list(POLS):
        v = np.array([res[m][k] for k in keys], float); t = np.mean([tok[m][k] for k in keys]); _, lo, hi = A.bootstrap_ci(v)
        if m == "MAD":
            L.append(f"| {m} | {100*v.mean():.1f} [{100*lo:.1f}, {100*hi:.1f}] | {t:.0f} | – | – |"); continue
        dd = A.paired_diff(v, mad)
        L.append(f"| {m} | {100*v.mean():.1f} [{100*lo:.1f}, {100*hi:.1f}] | {t:.0f} | {100*dd['diff']:+.1f} "
                 f"[{100*dd['lo']:+.1f}, {100*dd['hi']:+.1f}] | {dd['mcnemar_p']:.3g} |")
    L += ["", "| Comparison | Δ (pp) [95% CI] | A-only / B-only | McNemar p |", "|---|---|---|---|"]
    for a in POLS:
        for b in ("SC-8", "MAD-M2(S)", "MAD-M2(O)", "CW-vote(6)"):
            if b in res:
                dd = A.paired_diff([res[a][k] for k in keys], [res[b][k] for k in keys])
                L.append(f"| {a} vs {b} | {100*dd['diff']:+.1f} [{100*dd['lo']:+.1f}, {100*dd['hi']:+.1f}] | "
                         f"{dd['a_only']}/{dd['b_only']} | {dd['mcnemar_p']:.3g} |")
    dsets = sorted({Q[k]["ds"] for k in keys})
    L += ["", "| Method | " + " | ".join(dsets) + " |", "|---" * (1 + len(dsets)) + "|"]
    for m in ["MAD", "SC-8"] + list(POLS):
        L.append(f"| {m} | " + " | ".join(f"{100*np.mean([res[m][k] for k in keys if Q[k]['ds'] == d]):.1f}" for d in dsets) + " |")
    open(f"{out}/llama_transfer_real.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    {"offline": lambda: offline(sys.argv[2]), "eval": lambda: evaluate(sys.argv[2], sys.argv[3])}[sys.argv[1]]()
