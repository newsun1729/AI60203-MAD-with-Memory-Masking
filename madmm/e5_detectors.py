"""E5: detector benchmark + break-even figure (CPU only).

python -m madmm.e5_detectors <out_dir>

Signals for every pool answer (2,867 q x 8, Qwen):
  verbal       YES/NOT SURE/NO of the M2(S) pass (agents 0-2 only)       1 / 0.5 / 0
  repo_ppl     exp(mean rank-1 log-prob)  (paper's M2(O) score)
  mean_lp      mean sampled-token log-prob
  mean_conf, lowest_group_conf, tail_conf, bottom10_conf    DeepConf token-confidence signals
  neg_len      -(output tokens)
  agreement    share of the other 7 pool answers with the same answer (self-consistency)
  ptrue        p(Yes) / (p(Yes)+p(No)) on a separate judge pass (Kadavath et al.)
  program      share of 3 program-of-thought outputs that match the answer (maths sets only)
  combiner     logistic regression on all of the above (+ within-question centred copies), trained on cal split
Discrimination on the test split: pooled AUROC, and within-question AUROC = P(correct answer scores above a wrong
answer to the same question), ties 1/2, over all (correct, wrong) pairs.
Break-even: Plan's Acc(t, r) under the fitted E3 surface; contour where it equals 6-sample voting and MAD.
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.special import expit, logit, logsumexp

from madmm import analysis as A
from madmm import core
from madmm.analyze_e3e4 import fit, load_e3, predict

SURF = "plan+bp"  # best held-out E3 model; free slope on logit p_q

SIGNALS = ["verbal", "repo_ppl", "mean_lp", "mean_conf", "lowest_group_conf", "tail_conf", "bottom10_conf",
           "neg_len", "agreement", "ptrue", "program", "prm", "prm_last"]
AGENT_ONLY = ["verbal", "prm", "prm_last"]  # exist for agents 0-2 only, so kept out of the 8-answer combiner
ROOT = core.ROOT


def ptrue_from_ft(ft):
    yes = [lp for t, lp in ft if t.strip().strip(".").lower() == "yes"]
    no = [lp for t, lp in ft if t.strip().strip(".").lower() == "no"]
    if not yes and not no:
        return float("nan")
    ly = logsumexp(yes) if yes else -50.0
    ln = logsumexp(no) if no else -50.0
    return float(expit(ly - ln))


def build_table():
    pool = A.load_pool(str(ROOT / "results/main/pool/*.jsonl"), keep_text=False)
    verbal = {}
    for r in A.iter_records(str(ROOT / "results/main/m2s_eval/*.jsonl")):
        _, k, i = r["rid"].split("|")
        lab = core.subjective_label(r["samples"][0]["text"]) if r.get("samples") else "missing"
        verbal[(k, int(i))] = 1.0 if lab == "yes" else (0.0 if lab == "no" else 0.5)
    ptrue = {}
    for r in A.iter_records(str(ROOT / "results/e3k/out/ptrue/*.jsonl")):
        _, k, i = r["rid"].split("|")
        s = r["samples"][0] if r.get("samples") else {}
        ptrue[(k, int(i))] = ptrue_from_ft(s.get("ft", []))
    progs = json.load(open(ROOT / "results/e5/prog_outputs.json"))
    prm = {}  # Qwen2.5-Math-PRM-7B step rewards (maths sets, agents 0-2)
    pp = ROOT / "results/e5/prm.jsonl"
    if pp.exists():
        for r in map(json.loads, open(pp)):
            _, k, i = r["rid"].split("|")
            if r["step_p"]:
                prm[(k, int(i))] = (min(r["step_p"]), r["step_p"][-1])
    rows = []
    for k, P in pool.items():
        d = P["dataset"]; S = P["samples"]
        canons = [s["canon"] if s["answer"] not in ("", None) else None for s in S]
        cnt = Counter(c for c in canons if c is not None)
        po = progs.get(k)
        pc = {}
        for i, s in enumerate(S):
            if po is None:
                prog = float("nan")
            else:
                outs = [o for o in po if o is not None]
                if s["answer"] in ("", None) or not outs:
                    prog = 0.0
                else:
                    key = canons[i]
                    if key not in pc:
                        pc[key] = np.mean([core.grade(o, s["answer"], d) == 1 or core.canon(o, d) == key for o in outs])
                    prog = pc[key] * len(outs) / 3
            rows.append({
                "key": k, "i": i, "ds": d, "split": core.split_of(k), "y": float(s["correct"] == 1),
                "canon": canons[i],
                "verbal": verbal.get((k, i), float("nan")),
                "repo_ppl": s.get("repo_ppl", float("nan")), "mean_lp": s.get("mean_lp", float("nan")),
                "mean_conf": s.get("mean_conf"), "lowest_group_conf": s.get("lowest_group_conf"),
                "tail_conf": s.get("tail_conf"), "bottom10_conf": s.get("bottom10_conf"),
                "neg_len": -float(s["n_out"]),
                "agreement": (cnt[canons[i]] - 1) / (len(S) - 1) if canons[i] is not None else 0.0,
                "ptrue": ptrue.get((k, i), float("nan")), "program": prog,
                "prm": prm.get((k, i), (float("nan"),))[0], "prm_last": prm.get((k, i), (0, float("nan")))[1],
            })
    return rows


def auroc(score, y):
    from sklearn.metrics import roc_auc_score
    m = np.isfinite(score)
    if len(set(y[m])) < 2:
        return float("nan")
    return float(roc_auc_score(y[m], score[m]))


def within_auroc(score, y, qid):
    by = defaultdict(lambda: ([], []))
    for s, yy, q in zip(score, y, qid):
        if np.isfinite(s):
            by[q][int(yy)].append(s)
    num = den = 0.0
    for q, (w, c) in by.items():
        if not w or not c:
            continue
        w = np.array(w); c = np.array(c)
        diff = c[:, None] - w[None, :]
        num += (diff > 0).sum() + 0.5 * (diff == 0).sum(); den += diff.size
    return num / den if den else float("nan"), int(den)


def features(rows, cols, med=None):
    X = np.array([[r[c] if r[c] is not None else np.nan for c in cols] for r in rows], float)
    if med is None:
        med = np.nanmedian(X, axis=0)
    miss = ~np.isfinite(X)
    X = np.where(miss, med, X)
    # within-question centred copies
    qid = np.array([r["key"] for r in rows])
    Xc = np.zeros_like(X)
    for q in np.unique(qid):
        m = qid == q
        Xc[m] = X[m] - X[m].mean(0)
    ds = sorted({"gsm8k", "math", "mmlu_pro", "aime24", "aime25"})
    D = np.array([[r["ds"] == d for d in ds] for r in rows], float)
    return np.hstack([X, Xc, miss.astype(float), D]), med


def main(out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    rows = build_table()
    json.dump(rows, open(out / "signals.json", "w"))
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    cal = [r for r in rows if r["split"] == "cal"]; test = [r for r in rows if r["split"] == "test"]
    cols = [c for c in SIGNALS if c not in AGENT_ONLY]
    Xtr, med = features(cal, cols); Xte, _ = features(test, cols, med)
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=0.5, max_iter=5000).fit(sc.transform(Xtr), [r["y"] for r in cal])
    for r, p in zip(test, clf.predict_proba(sc.transform(Xte))[:, 1]):
        r["combiner"] = float(p)
    for r, p in zip(cal, clf.predict_proba(sc.transform(Xtr))[:, 1]):
        r["combiner"] = float(p)
    sigs = SIGNALS + ["combiner"]
    y = np.array([r["y"] for r in test]); q = np.array([r["key"] for r in test])
    a03 = np.array([r["i"] < 3 for r in test])
    maths = np.array([r["ds"] != "mmlu_pro" for r in test])
    L = ["# E5. Detector benchmark (Qwen2.5-7B pool, test split: 2,300 questions x 8 answers)", "",
         "Within-question AUROC = how often a correct answer outscores a wrong answer to the same question (what a mask "
         "can use). Pooled AUROC also rewards knowing which questions are easy.", "",
         "| Signal | pooled AUROC | within-q AUROC (8 answers) | within-q AUROC, agents 0-2 | within-q, maths only | # pairs (8) |",
         "|---|---|---|---|---|---|"]
    disc = {}
    for s in sigs:
        v = np.array([r.get(s, np.nan) if r.get(s) is not None else np.nan for r in test], float)
        w8, npairs = within_auroc(v, y, q)
        w3, _ = within_auroc(v[a03], y[a03], q[a03])
        wm, _ = within_auroc(v[maths], y[maths], q[maths])
        disc[s] = (auroc(v, y), w8, w3, wm)
        L.append(f"| {s} | {disc[s][0]:.3f} | {w8:.3f} | {w3:.3f} | {wm:.3f} | {npairs} |")
    L += ["", "verbal exists only for agents 0-2; program only for maths sets (NaN elsewhere, excluded from that row). "
          "prm = Qwen2.5-Math-PRM-7B, minimum step reward (prm_last = reward of the final-answer step); maths sets, "
          "agents 0-2 only, so it is not part of the combiner.", ""]

    # ---------------- break-even
    e3rows = load_e3(str(ROOT / "results/e2/out/e3e4/*.jsonl"), json.load(open(ROOT / "results/main/e3_meta.json")),
                     A.items_by_key(), A.load_pool(str(ROOT / "results/main/pool/*.jsonl"), keep_text=False))
    c_ = np.array([r["c"] for r in e3rows], float); e_ = np.array([r["e"] for r in e3rows], float)
    p_ = np.array([r["p"] for r in e3rows], float); y_ = np.array([r["y"] for r in e3rows], float)
    th = fit(SURF, c_, e_, p_, y_)

    def f(c, e, p):
        if c == 0 and e == 0:
            return p  # nothing kept -> solve again
        return float(predict(SURF, th, c, e, p))

    def maj3(x):
        return x ** 3 + 3 * x ** 2 * (1 - x)

    byq = defaultdict(list)
    for r in test:
        byq[r["key"]].append(r)
    Q = []
    for k, R in byq.items():
        R = sorted(R, key=lambda r: r["i"])
        p = (sum(r["y"] for r in R) + 0.5) / (len(R) + 1)
        c0 = int(sum(r["y"] for r in R[:3])); Q.append((c0, 3 - c0, p))
    cache = {}

    def acc_tr(t, r):
        tot = 0.0
        for c, e, p in Q:
            kk = (c, e, round(p, 4), t, r)
            if kk not in cache:
                v = 0.0
                for cc in range(c + 1):
                    pc = math.comb(c, cc) * (1 - r) ** cc * r ** (c - cc)
                    for ee in range(e + 1):
                        pe = math.comb(e, ee) * (1 - t) ** ee * t ** (e - ee)
                        v += pc * pe * maj3(f(cc, ee, p))
                cache[kk] = v
            tot += cache[kk]
        return tot / len(Q)

    # reference levels (measured on test split)
    per = json.load(open(ROOT / "results/main/e2_per_question.json"))
    tk = [k for k in byq]
    ref = {}
    for m in ("CoT-SC", "MAD", "MAD-M2(S)", "MAD-M2(O)", "SC-8"):
        vals = [per[k][m][0] for k in tk if k in per and m in per[k]]
        ref[m] = float(np.mean(vals)) if vals else float("nan")
    grid = np.linspace(0, 1, 41)
    Z = np.array([[acc_tr(t, r) for r in grid] for t in grid])  # Z[t_idx, r_idx]
    mad_pred = acc_tr(0.0, 0.0)
    oracle_pred = acc_tr(1.0, 0.0)

    # detector curves on agents 0-2: thresholds -> (r = correct masked rate, t = wrong masked rate)
    curves = {}
    best = {}
    for s in sigs:
        v = np.array([r.get(s, np.nan) if r.get(s) is not None else np.nan for r in test], float)
        m = a03 & np.isfinite(v)
        if m.sum() < 100:
            continue
        vv, yy = v[m], y[m]
        ths = np.unique(np.quantile(vv, np.linspace(0, 1, 41)))
        pts = [(float(np.mean(vv[yy == 1] < h)), float(np.mean(vv[yy == 0] < h))) for h in ths]  # mask if score < h
        curves[s] = pts
        accs = [acc_tr(t, r) for r, t in pts]
        j = int(np.argmax(accs)); best[s] = (accs[j], pts[j])
    L += ["## Break-even (fitted E3 surface, test split, 3 agents, majority of 3)", "",
          f"Surface check: predicted MAD {100*mad_pred:.1f}% vs measured {100*ref['MAD']:.1f}%; oracle mask predicted "
          f"{100*oracle_pred:.1f}%. Measured 6-sample voting {100*ref['CoT-SC']:.1f}%, SC-8 {100*ref['SC-8']:.1f}%, "
          f"M2(S) {100*ref['MAD-M2(S)']:.1f}%, M2(O) {100*ref['MAD-M2(O)']:.1f}%.", "",
          "Best operating point of each detector as a mask (threshold chosen on test for the upper bound):", "",
          "| Detector | best predicted acc | correct masked r | wrong masked t | Δ vs predicted MAD (pp) |", "|---|---|---|---|---|"]
    for s, (a, (r_, t_)) in sorted(best.items(), key=lambda kv: -kv[1][0]):
        L.append(f"| {s} | {100*a:.1f} | {r_:.2f} | {t_:.2f} | {100*(a-mad_pred):+.1f} |")
    # break-even rate: for each r, smallest t at which Acc >= MAD and >= CoT-SC
    L += ["", "Break-even: wrong-answer masking rate t needed to match MAD (predicted) at a given correct-answer masking rate r:", "",
          "| r | t to match MAD | t to beat MAD by 2 pp |", "|---|---|---|"]
    for r_ in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5):
        tt = [t for t in grid if acc_tr(t, r_) >= mad_pred - 1e-9]
        tt2 = [t for t in grid if acc_tr(t, r_) >= mad_pred + 0.02]
        L.append(f"| {r_:.2f} | {tt[0] if tt else float('nan'):.3f} | {tt2[0] if tt2 else float('nan'):.3f} |")
    L.append("")

    json.dump({"grid": grid.tolist(), "Z": Z.tolist(), "curves": curves, "mad_pred": mad_pred, "oracle_pred": oracle_pred,
               "ref": ref, "best": best}, open(out / "breakeven_data.json", "w"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    cs = ax.contourf(grid, grid, 100 * Z, levels=20, cmap="viridis")
    fig.colorbar(cs, label="predicted accuracy, %")
    for lvl, name, sty in [(mad_pred, "MAD", "-"), (ref["CoT-SC"], "6-sample vote", "--")]:
        cc = ax.contour(grid, grid, Z, levels=[lvl], colors="white", linestyles=sty, linewidths=1.6)
        ax.clabel(cc, fmt={lvl: name}, fontsize=8)
    show = ["combiner", "agreement", "ptrue", "verbal", "repo_ppl", "mean_conf"]
    for s in show:
        if s in curves:
            pts = curves[s]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], lw=1.4, label=s)
    if "verbal" in best:
        pass
    ax.set_xlabel("r: share of correct answers masked")
    ax.set_ylabel("t: share of wrong answers masked")
    ax.set_title("Break-even: masking beats MAD only above the solid line")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(out / "breakeven.png", dpi=160)
    json.dump({"theta": list(map(float, th)), "mad_pred": mad_pred, "ref": ref, "best": best, "disc": disc},
              open(out / "e5_summary.json", "w"))
    open(out / "e5_tables.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1])
