"""E6: Select-or-Debate. Offline policy search on the cal split under the fitted E3 surface, then job building.

python -m madmm.e6_policy search <out_dir>            combiners, simulation, grid search, chosen policies
python -m madmm.e6_policy jobs <out_dir> <jobs.jsonl> real round-2 jobs for chosen policies (+ ablations), test split

Policy (per question, 3 first-round agents, each with a calibrated P(correct) from a combiner):
  stop     all 3 agree and max score >= t_stop                     -> return it, no round 2
  select   max score >= t_sel                                      -> return best-scoring answer
  debate   keep answers with score >= t_keep (always the best one); add the best dissenting answer if >= t_dis
  resolve  max score < t_keep                                      -> 3 fresh CoT samples, no memories
Aggregation in round 2: majority of 3 (simulated); the all-round confidence-weighted vote is an ablation on real runs.
Combiners use only what 3 agents provide: 'free' = log-prob signals + agreement among the 3 (no extra calls);
'full' = free + P(True) pass + 3 programs (maths sets).
"""
import itertools
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from madmm import analysis as A
from madmm import core
from madmm.analyze_e3e4 import fit, load_e3, predict

ROOT = core.ROOT
SURF = "plan+bp"
FREE = ["repo_ppl", "mean_lp", "mean_conf", "lowest_group_conf", "tail_conf", "bottom10_conf", "neg_len", "agree3"]
FULL = FREE + ["ptrue", "program"]
DEBATE_OVERHEAD = 120  # debate wrapper tokens beyond the CoT prompt
PTRUE_OVERHEAD = 60
PROG_OUT = 250


def load_questions():
    sig = json.load(open(ROOT / "results/e5/signals.json"))
    pool = A.load_pool(str(ROOT / "results/main/pool/*.jsonl"), keep_text=False)
    byq = defaultdict(dict)
    for r in sig:
        byq[r["key"]][r["i"]] = r
    Q = {}
    for k, R in byq.items():
        S = pool[k]["samples"]
        ag = [dict(R[i]) for i in range(3)]
        for i, a in enumerate(ag):
            a["agree3"] = sum(ag[j]["canon"] == a["canon"] and a["canon"] is not None for j in range(3) if j != i) / 2
            a["n_out"] = S[i]["n_out"]; a["n_in"] = S[i]["n_in"]
            a["program"] = a["program"] if a["program"] == a["program"] else np.nan
        p = (sum(R[i]["y"] for i in range(8)) + 0.5) / 9
        Q[k] = {"key": k, "ds": ag[0]["ds"], "split": ag[0]["split"], "agents": ag, "p": p,
                "n_in": S[0]["n_in"], "mean_out": float(np.mean([s["n_out"] for s in S])),
                # 'resolve' simulated with the real held-out pool samples 3-5 (majority vote)
                "resolve_correct": A.graded_vote(S[3:6], pool[k]["dataset"], pool[k]["gold"]),
                "resolve_tokens": sum(s["n_in"] + s["n_out"] for s in S[3:6])}
    return Q


def feats(agents, cols, med):
    X = np.array([[a.get(c, np.nan) if a.get(c) is not None else np.nan for c in cols] for a in agents], float)
    miss = ~np.isfinite(X)
    X = np.where(miss, med, X)
    Xc = X - X.mean(0, keepdims=True)  # within-question centred
    return np.hstack([X, Xc, miss.astype(float)])


def train_combiners(Q):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    cal = [q for q in Q.values() if q["split"] == "cal"]
    out = {}
    for name, cols in (("free", FREE), ("full", FULL)):
        allX = np.array([[a.get(c, np.nan) for c in cols] for q in cal for a in q["agents"]], float)
        med = np.nanmedian(allX, axis=0)

        def XY(qs):
            X = np.vstack([feats(q["agents"], cols, med) for q in qs]); y = np.array([a["y"] for q in qs for a in q["agents"]])
            return X, y
        # out-of-fold scores on cal (5 folds by question) so thresholds are tuned on honest scores
        rng = np.random.default_rng(0); folds = rng.permutation(len(cal)) % 5
        for f in range(5):
            tr = [q for q, ff in zip(cal, folds) if ff != f]; te = [q for q, ff in zip(cal, folds) if ff == f]
            X, y = XY(tr); sc = StandardScaler().fit(X)
            m = LogisticRegression(C=0.5, max_iter=5000).fit(sc.transform(X), y)
            for q in te:
                ps = m.predict_proba(sc.transform(feats(q["agents"], cols, med)))[:, 1]
                for a, pp in zip(q["agents"], ps):
                    a[f"s_{name}"] = float(pp)
        X, y = XY(cal); sc = StandardScaler().fit(X)
        m = LogisticRegression(C=0.5, max_iter=5000).fit(sc.transform(X), y)
        for q in Q.values():
            if q["split"] != "cal":
                ps = m.predict_proba(sc.transform(feats(q["agents"], cols, med)))[:, 1]
                for a, pp in zip(q["agents"], ps):
                    a[f"s_{name}"] = float(pp)
        out[name] = {"cols": cols, "med": med.tolist(), "coef": m.coef_.tolist(), "intercept": m.intercept_.tolist(),
                     "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist()}
    return out


def surface():
    e3 = load_e3(str(ROOT / "results/e2/out/e3e4/*.jsonl"), json.load(open(ROOT / "results/main/e3_meta.json")),
                 A.items_by_key(), A.load_pool(str(ROOT / "results/main/pool/*.jsonl"), keep_text=False))
    c = np.array([r["c"] for r in e3], float); e = np.array([r["e"] for r in e3], float)
    p = np.array([r["p"] for r in e3], float); y = np.array([r["y"] for r in e3], float)
    return fit(SURF, c, e, p, y)


def maj3(x):
    return x ** 3 + 3 * x ** 2 * (1 - x)


def decide(q, pol):
    """-> ('stop'|'select', agent idx) | ('debate', kept idx list) | ('resolve', None)"""
    s = pol["score"]; A_ = q["agents"]
    sc = [a.get(f"s_{s}", 0.0) if s not in ("all", "verbal_yes", "ppl_top") else 0.0 for a in A_]
    if s == "all":  # MAD
        return "debate", [0, 1, 2]
    if s == "verbal_yes":  # M2(S) loose
        return "debate", [i for i, a in enumerate(A_) if a["verbal"] != 0.0]
    if s == "ppl_top":  # M2(O) repo rule
        from madmm.build_round2 import objective_mask
        return "debate", [i for i, k in enumerate(objective_mask([a["repo_ppl"] for a in A_])) if k]
    best = int(np.argmax(sc))
    agree = all(a["canon"] == A_[0]["canon"] and a["canon"] is not None for a in A_)
    if pol.get("t_stop") is not None and agree and sc[best] >= pol["t_stop"]:
        return "stop", best
    if pol.get("t_sel") is not None and sc[best] >= pol["t_sel"]:
        return "select", best
    if sc[best] < pol["t_keep"]:
        return ("resolve", None) if pol.get("resolve", True) else ("debate", [0, 1, 2])
    kept = [i for i in range(3) if sc[i] >= pol["t_keep"]]
    if pol.get("t_dis") is not None:
        dis = [i for i in range(3) if i not in kept and A_[i]["canon"] != A_[best]["canon"] and sc[i] >= pol["t_dis"]]
        if dis:
            kept.append(max(dis, key=lambda i: sc[i]))
    return "debate", sorted(kept)


def score_cost(q, pol):
    if pol["score"] == "full":
        c = sum(a["n_in"] + a["n_out"] + PTRUE_OVERHEAD for a in q["agents"])
        if q["ds"] != "mmlu_pro":
            c += 3 * (q["n_in"] + PROG_OUT)
        return c
    if pol["score"] == "verbal_yes":
        return sum(a["n_in"] + a["n_out"] + q["mean_out"] for a in q["agents"])  # YES/NO pass ~ one CoT
    return 0.0


def simulate(q, pol, th):
    A_ = q["agents"]
    r1 = sum(a["n_in"] + a["n_out"] for a in A_)
    act, arg = decide(q, pol)
    tok = r1 + score_cost(q, pol)
    if act in ("stop", "select"):
        return A_[arg]["y"], tok, act
    if act == "resolve":
        return q["resolve_correct"], tok + q["resolve_tokens"], act
    c = sum(A_[i]["y"] == 1 for i in arg); e = len(arg) - c
    f = q["p"] if (c == 0 and e == 0) else float(predict(SURF, th, c, e, q["p"]))
    mem = sum(A_[i]["n_out"] for i in arg)
    tok += 3 * (q["n_in"] + DEBATE_OVERHEAD + mem) + 3 * q["mean_out"]
    return maj3(f), tok, act


def evaluate(Qs, pol, th):
    acc, tok, acts = [], [], defaultdict(int)
    for q in Qs:
        a, t, act = simulate(q, pol, th); acc.append(a); tok.append(t); acts[act] += 1
    n = len(Qs)
    return float(np.mean(acc)), float(np.mean(tok)), {k: v / n for k, v in acts.items()}


GRID = {"t_stop": [None, 0.6, 0.8, 0.9], "t_sel": [None, 0.7, 0.8, 0.9, 0.95],
        "t_keep": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5], "t_dis": [None, 0.05, 0.15], "resolve": [True, False]}


def search(out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    Q = load_questions(); comb = train_combiners(Q); th = surface()
    cal = [q for q in Q.values() if q["split"] == "cal"]; test = [q for q in Q.values() if q["split"] == "test"]
    base = {"MAD": {"score": "all"}, "M2(S)": {"score": "verbal_yes"}, "M2(O)": {"score": "ppl_top"}}
    L = ["# E6. Select-or-Debate: offline policy search (cal split, fitted E3 surface)", "",
         f"Surface {SURF}, theta={np.round(th, 3).tolist()}. Accuracy = predicted majority-of-3 for debates; stop/select/"
         "resolve use the real pool answers. Tokens = estimated input+output per question.", "",
         "## Baselines as points of the policy space (predicted)", "",
         "| Policy | cal acc | cal tok/q | test acc | test tok/q |", "|---|---|---|---|---|"]
    res_b = {}
    for n, pol in base.items():
        a1, t1, _ = evaluate(cal, pol, th); a2, t2, _ = evaluate(test, pol, th); res_b[n] = (a2, t2)
        L.append(f"| {n} | {100*a1:.1f} | {t1:.0f} | {100*a2:.1f} | {t2:.0f} |")
    mad_cal = evaluate(cal, base["MAD"], th)
    rows = []
    for score in ("free", "full"):
        for vals in itertools.product(*GRID.values()):
            pol = dict(zip(GRID, vals)); pol["score"] = score
            if pol["t_sel"] is not None and pol["t_stop"] is not None and pol["t_stop"] >= pol["t_sel"]:
                continue  # stop rule would be dominated by select
            a, t, acts = evaluate(cal, pol, th)
            rows.append((a, t, pol, acts))
    json.dump([(a, t, p, ac) for a, t, p, ac in rows], open(out / "e6_grid.json", "w"))
    # chosen policies (cal only): best accuracy within MAD's token budget, and best accuracy at <= 60% of it
    chosen = {}
    for score in ("free", "full"):
        R = [r for r in rows if r[2]["score"] == score]
        for label, budget in (("acc", 1.0), ("cheap", 0.6)):
            ok = [r for r in R if r[1] <= budget * mad_cal[1]]
            if ok:
                chosen[f"SoD-{score}-{label}"] = max(ok, key=lambda r: (round(r[0], 4), -r[1]))
    L += ["", f"MAD on cal: predicted {100*mad_cal[0]:.1f}%, {mad_cal[1]:.0f} tok/q.", "",
          "## Chosen on cal (budget = share of MAD tokens), evaluated on test (predicted)", "",
          "| Policy | thresholds | cal acc | cal tok | test acc | test tok | Δ vs MAD (test, pp) | actions on test |",
          "|---|---|---|---|---|---|---|---|"]
    for n, (a, t, pol, _) in chosen.items():
        a2, t2, acts = evaluate(test, pol, th)
        thr = ", ".join(f"{k}={v}" for k, v in pol.items() if k != "score")
        L.append(f"| {n} | {thr} | {100*a:.1f} | {t:.0f} | {100*a2:.1f} | {t2:.0f} | {100*(a2-res_b['MAD'][0]):+.1f} | "
                 + ", ".join(f"{k} {100*v:.0f}%" for k, v in sorted(acts.items())) + " |")
    # ablations around SoD-full-acc (one switch each)
    if "SoD-full-acc" in chosen:
        P0 = chosen["SoD-full-acc"][2]
        abl = {"no stop rule": dict(P0, t_stop=None), "no select": dict(P0, t_sel=None),
               "no dissent rule": dict(P0, t_dis=None), "no resolve (debate all-wrong)": dict(P0, resolve=False),
               "free combiner": dict(P0, score="free"),
               "hard mask only (no stop/select)": dict(P0, t_stop=None, t_sel=None)}
        L += ["", "## Ablations of SoD-full-acc (predicted, test)", "", "| Variant | test acc | test tok |", "|---|---|---|"]
        for n, pol in abl.items():
            a2, t2, _ = evaluate(test, pol, th)
            L.append(f"| {n} | {100*a2:.1f} | {t2:.0f} |")
    # frontier figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for score, col in (("free", "tab:blue"), ("full", "tab:orange")):
        R = [r for r in rows if r[2]["score"] == score]
        ax.scatter([r[1] for r in R], [100 * r[0] for r in R], s=3, alpha=0.25, color=col, label=f"SoD ({score} combiner)")
    for n, pol in base.items():
        a1, t1, _ = evaluate(cal, pol, th)
        ax.scatter([t1], [100 * a1], marker="x", color="k"); ax.annotate(n, (t1, 100 * a1), fontsize=8)
    ax.set_xlabel("estimated tokens per question"); ax.set_ylabel("predicted accuracy on cal, %")
    ax.set_title("Policy space under the fitted response surface"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "e6_frontier.png", dpi=160)
    json.dump({"theta": list(map(float, th)), "combiners": comb,
               "chosen": {n: {"pol": r[2], "cal_acc": r[0], "cal_tok": r[1]} for n, r in chosen.items()}},
              open(out / "e6_policies.json", "w"))
    # per-question scores for job building
    json.dump({k: [{f"s_{s}": a.get(f"s_{s}") for s in ("free", "full")} for a in q["agents"]] for k, q in Q.items()},
              open(out / "e6_scores.json", "w"))
    open(out / "e6_tables.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1] == "search":
        search(sys.argv[2])


TAG = {2: "high", 1: "medium", 0: "low"}


def build_jobs(out_dir, jobs_path, policies=("SoD-full-acc", "SoD-free-cheap")):
    """Real round-2 jobs on the test split. Contexts identical to MAD's (all 3 kept) reuse the measured MAD run;
    'resolve' reuses pool samples 3-5 (fresh CoT samples from the same prompt). Also a confidence-tag ablation:
    all 3 memories shown with the combiner's confidence, for questions SoD-full-acc sends to debate."""
    P = json.load(open(f"{out_dir}/e6_policies.json"))
    S = json.load(open(f"{out_dir}/e6_scores.json"))
    Q = load_questions()
    for k, q in Q.items():
        for a, s in zip(q["agents"], S[k]):
            a.update(s)
    pool = A.load_pool(str(ROOT / "results/main/pool/*.jsonl"), keep_text=True)
    jobs, plan = {}, defaultdict(dict)
    for name in policies:
        pol = P["chosen"][name]["pol"]
        for k, q in Q.items():
            if q["split"] != "test":
                continue
            act, arg = decide(q, pol)
            plan[name][k] = [act, arg]
            if act == "debate" and arg != [0, 1, 2] and arg:
                rid = f"sod|{k}|{''.join(map(str, arg))}"
                if rid not in jobs:
                    Sm = pool[k]["samples"]
                    mems = [core.memory_view(Sm[i]) for i in arg]
                    jobs[rid] = {"rid": rid, "prompt": core.debate_prompt(pool[k]["query"], mems), "n": 3, "max_tokens": 4096}
    # confidence-tag ablation
    for k, (act, arg) in plan["SoD-full-acc"].items():
        if act != "debate":
            continue
        Sm = pool[k]["samples"]; q = Q[k]
        mems = []
        for i in range(3):
            s = q["agents"][i]["s_full"]
            m = core.memory_view(Sm[i]); m["confidence"] = TAG[2 if s >= 0.7 else (1 if s >= 0.3 else 0)]
            mems.append(m)
        rid = f"sodtag|{k}"
        jobs[rid] = {"rid": rid, "prompt": core.debate_prompt(pool[k]["query"], mems), "n": 3, "max_tokens": 4096}
    with open(jobs_path, "w") as f:
        for j in jobs.values():
            f.write(json.dumps(j) + "\n")
    json.dump(plan, open(f"{out_dir}/e6_plan.json", "w"))
    print(jobs_path, len(jobs), {n: dict(__import__("collections").Counter(v[0] for v in plan[n].values())) for n in plan})


if __name__ == "__main__" and sys.argv[1] == "jobs":
    build_jobs(sys.argv[2], sys.argv[3])
