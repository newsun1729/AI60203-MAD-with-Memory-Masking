"""JEEBench with negative marking: abstain below a confidence threshold tuned on cal (2016-2021), scored on test
(2022-2023). Compares the JEEBench authors' confidence (vote share over 8 samples) with a learned detector
(log-prob signals + leave-one-out agreement), and debate answers with their round-2 agreement.

python -m madmm.jee_abstain <jee_results_dir> <out_dir>
Abstention only matters for the negatively marked types (MCQ, MCQ(multiple)); Integer/Numeric are always answered.
"""
import json
import os
import sys
from collections import Counter

import numpy as np

from madmm import jee
from madmm.analysis import signals_from_sample

NEG = ("MCQ", "MCQ(multiple)")
FEATS = ["loo_agree", "mean_conf", "tail_conf", "lowest_group_conf", "bottom10_conf", "mean_lp", "repo_ppl",
         "log_len", "truncated", "is_none"]


def load(path):
    return {r["rid"]: r for r in map(json.loads, open(path))}


def vote(answers):
    c = Counter(answers); best = max(c.values())
    return next(a for a in answers if c[a] == best)


def sample_rows(K, recs):
    rows = []
    for k, d in K.items():
        S = recs[f"pool|{k}"]["samples"]
        ans = [jee.parse(s["text"], d["type"]) for s in S]
        for i, s in enumerate(S):
            sg = signals_from_sample(s)
            f = {"loo_agree": sum(a == ans[i] for j, a in enumerate(ans) if j != i) / (len(ans) - 1),
                 "log_len": np.log1p(s["n_out"]), "truncated": float(s["finish"] == "length"),
                 "is_none": float(ans[i] == "None")}
            f.update({x: sg.get(x) for x in FEATS if x not in f})
            rows.append({"key": k, "i": i, "type": d["type"], "split": jee.split(d), "ans": ans[i],
                         "y": jee.is_correct(d["gold"], ans[i], d["type"]), **f})
    return rows


def X_of(rows, med=None):
    X = np.array([[r[f] if r[f] is not None and np.isfinite(r[f]) else np.nan for f in FEATS] for r in rows], float)
    med = np.nanmedian(X, 0) if med is None else med
    X = np.where(np.isnan(X), med, X)
    T = np.array([[r["type"] == t for t in sorted(jee.PREFIX)] for r in rows], float)
    return np.hstack([X, T]), med


def detector(rows):
    """Out-of-fold scores on cal (5 folds grouped by question), cal-trained scores on test."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    cal = [r for r in rows if r["split"] == "cal"]; test = [r for r in rows if r["split"] == "test"]

    def fit(tr):
        X, med = X_of(tr); sc = StandardScaler().fit(X)
        clf = LogisticRegression(C=0.5, max_iter=5000).fit(sc.transform(X), [r["y"] for r in tr])
        return lambda rs: clf.predict_proba(sc.transform(X_of(rs, med)[0]))[:, 1]

    qs = sorted({r["key"] for r in cal}); rng = np.random.default_rng(0); fold = dict(zip(qs, rng.permutation(len(qs)) % 5))
    for f in range(5):
        tr = [r for r in cal if fold[r["key"]] != f]; te = [r for r in cal if fold[r["key"]] == f]
        for r, p in zip(te, fit(tr)(te)):
            r["det"] = float(p)
    for r, p in zip(test, fit(cal)(test)):
        r["det"] = float(p)


def auroc(y, s):
    y = np.asarray(y, bool); s = np.asarray(s, float)
    if y.all() or (~y).all():
        return float("nan")
    from scipy.stats import rankdata
    r = rankdata(s); n1 = y.sum(); n0 = (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def per_option(answers, tau):
    sh = {c: np.mean([c in a for a in answers]) for c in "ABCD"}
    sel = "".join(c for c in "ABCD" if sh[c] >= tau)
    return sel if sel else "None"


def main(jdir, out):
    os.makedirs(out, exist_ok=True)
    K = jee.by_key(); keys = sorted(K)
    recs = {**load(f"{jdir}/pool/lab.jsonl"), **load(f"{jdir}/e2_stage1/lab.jsonl"), **load(f"{jdir}/m2s/lab.jsonl")}
    rows = sample_rows(K, recs); detector(rows)
    by = {}
    for r in rows:
        by.setdefault(r["key"], []).append(r)
    # (answer, confidence) per question per method
    M = {}
    for k in keys:
        S = sorted(by[k], key=lambda r: r["i"]); ans = [r["ans"] for r in S]; v = vote(ans)
        M.setdefault("SC-8, vote share (JEEBench)", {})[k] = (v, ans.count(v) / 8)
        M.setdefault("SC-8, detector", {})[k] = (v, float(np.mean([r["det"] for r in S if r["ans"] == v])))
        sc = Counter()
        for r in S:
            sc[r["ans"]] += r["det"]
        wv = max(sc, key=sc.get)
        M.setdefault("SC-8 det-weighted vote, detector", {})[k] = (wv, float(np.mean([r["det"] for r in S if r["ans"] == wv])))
        for m, pre in [("MAD", "mad"), ("M2(O)", "m2o"), ("M2(S)", "m2s")]:
            rec = recs.get(f"{pre}|{k}")
            a2 = [jee.parse(s["text"], K[k]["type"]) for s in rec["samples"]] if rec and rec.get("samples") else ["None"]
            fa = vote(a2)
            M.setdefault(f"{m}, round-2 agreement", {})[k] = (fa, a2.count(fa) / len(a2))
            M.setdefault(f"{m}, pool vote share of its answer", {})[k] = (fa, ans.count(fa) / 8)
    split = {k: jee.split(K[k]) for k in keys}; typ = {k: K[k]["type"] for k in keys}

    def marks(method, tau):  # tau: {type: threshold}
        out_ = {}
        for k in keys:
            a, c = M[method][k]
            if typ[k] in NEG and c < tau.get(typ[k], 0):
                a = "None"
            out_[k] = jee.exam_marks(K[k]["gold"], a, typ[k])
        return out_

    def tune(method):
        tau = {}
        for t in NEG:
            ks = [k for k in keys if split[k] == "cal" and typ[k] == t]
            cands = sorted({0.0} | {M[method][k][1] for k in ks} | {M[method][k][1] + 1e-9 for k in ks})
            best = max(cands, key=lambda th: (sum(jee.exam_marks(K[k]["gold"], "None" if M[method][k][1] < th else M[method][k][0], t)
                                                  for k in ks), -th))
            tau[t] = best
        return tau

    def boot(diff, n=10000):
        rng = np.random.default_rng(1); diff = np.asarray(diff)
        bs = diff[rng.integers(0, len(diff), (n, len(diff)))].sum(1)
        return np.percentile(bs, [2.5, 97.5])

    test = [k for k in keys if split[k] == "test"]; cal = [k for k in keys if split[k] == "cal"]
    negt = [k for k in test if typ[k] in NEG]
    L = ["# JEEBench with negative marking: abstention tuned on 2016-2021, scored on 2022-2023", "",
         f"Qwen2.5-7B-Instruct-AWQ. Exam marks (JEE-Advanced scheme: MCQ +3/-1, multi-correct +4/-2 or +1 per correct "
         f"option on partial answers, Integer/Numeric +3/0). Abstention applies to the negatively marked types only. "
         f"Thresholds (one per type) maximise cal marks; the test split has {len(test)} questions, {len(negt)} of them "
         f"negatively marked (max {sum(3 if typ[k]=='MCQ' else 4 for k in negt)} marks on those). "
         "Detector = logistic combiner of log-prob signals and leave-one-out agreement over the 8 samples, "
         "out-of-fold on cal, cal-trained on test. 95% CIs: paired bootstrap over test questions.", "",
         "| Method (answer, confidence) | AUROC test (neg-marked) | Cal marks: always / tuned | τ (MCQ, multi) | "
         "Test marks: always answer | Test marks: abstain | Δ [95% CI] | Test abstain % (neg-marked) | Neg-marked test marks: lost to wrong answers, always → abstain |",
         "|---|---|---|---|---|---|---|---|---|"]
    summ = {}; curves = {}
    for m in M:
        tau = tune(m); a0 = marks(m, {}); a1 = marks(m, tau)
        d = [a1[k] - a0[k] for k in test]; lo, hi = boot(d)
        abst = np.mean([M[m][k][1] < tau[typ[k]] for k in negt])
        au = auroc([jee.is_correct(K[k]["gold"], M[m][k][0], typ[k]) for k in negt], [M[m][k][1] for k in negt])
        neg0 = sum(min(a0[k], 0) for k in negt); neg1 = sum(min(a1[k], 0) for k in negt)
        L.append(f"| {m} | {au:.3f} | {sum(a0[k] for k in cal):.0f} / {sum(a1[k] for k in cal):.0f} | "
                 f"{tau['MCQ']:.2f}, {tau['MCQ(multiple)']:.2f} | {sum(a0[k] for k in test):.0f} | {sum(a1[k] for k in test):.0f} | "
                 f"{sum(d):+.0f} [{lo:+.0f}, {hi:+.0f}] | {100*abst:.0f} | {neg0:.0f} → {neg1:.0f} |")
        summ[m] = {"tau": tau, "test_always": sum(a0[k] for k in test), "test_abstain": sum(a1[k] for k in test),
                   "delta": sum(d), "ci": [lo, hi], "auroc": au, "cal_always": sum(a0[k] for k in cal),
                   "cal_tuned": sum(a1[k] for k in cal)}
        grid = np.linspace(0, 1, 41)
        curves[m] = {s: [sum(marks(m, {"MCQ": g, "MCQ(multiple)": g})[k] for k in ks) for g in grid]
                     for s, ks in (("cal", cal), ("test", test))}
    # per-option selection for multi-correct (option share >= tau_o), single MCQ uses the vote-share threshold
    S8 = {k: [r["ans"] for r in sorted(by[k], key=lambda r: r["i"])] for k in keys}
    mk = lambda ks, to: sum(jee.exam_marks(K[k]["gold"], per_option(S8[k], to), "MCQ(multiple)") for k in ks)
    cm = [k for k in cal if typ[k] == "MCQ(multiple)"]; tm = [k for k in test if typ[k] == "MCQ(multiple)"]
    tos = np.round(np.arange(0.125, 1.01, 0.125), 3)
    to = max(tos, key=lambda t: (mk(cm, t), -t))
    base = marks("SC-8, vote share (JEEBench)", tune("SC-8, vote share (JEEBench)"))
    po = {k: (jee.exam_marks(K[k]["gold"], per_option(S8[k], to), typ[k]) if typ[k] == "MCQ(multiple)" else base[k]) for k in keys}
    a0 = marks("SC-8, vote share (JEEBench)", {})
    d = [po[k] - a0[k] for k in test]; lo, hi = boot(d)
    L += ["", f"Per-option voting for multi-correct (keep each option chosen by ≥ τ_o of the 8 samples; τ_o = {to:.3f} "
          f"tuned on cal; single-correct MCQ as in the vote-share row): cal {sum(po[k] for k in cal):.0f}, "
          f"test {sum(po[k] for k in test):.0f} ({sum(d):+.0f} [{lo:+.0f}, {hi:+.0f}] vs always answering SC-8). "
          f"Multi-correct test marks: SC-8 vote {sum(a0[k] for k in tm):.0f}, per-option {sum(po[k] for k in tm):.0f}.", ""]
    summ["SC-8 per-option (multi)"] = {"tau_o": float(to), "test": sum(po[k] for k in test), "delta": sum(d), "ci": [lo, hi]}
    # detector vs vote share paired on the same answers
    a = marks("SC-8, detector", tune("SC-8, detector")); b = marks("SC-8, vote share (JEEBench)", tune("SC-8, vote share (JEEBench)"))
    d = [a[k] - b[k] for k in test]; lo, hi = boot(d)
    L.append(f"Detector vs vote share as the abstention signal (same SC-8 answers, test): {sum(d):+.0f} marks [{lo:+.0f}, {hi:+.0f}].")
    open(f"{out}/jee_abstain.md", "w").write("\n".join(L) + "\n")
    json.dump({"summary": summ, "curves": curves}, open(f"{out}/jee_abstain.json", "w"), indent=1, default=float)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
        grid = np.linspace(0, 1, 41)
        for m, c in [("SC-8, vote share (JEEBench)", "C0"), ("SC-8, detector", "C1"), ("MAD, round-2 agreement", "C2"),
                     ("M2(S), round-2 agreement", "C3")]:
            for j, s in enumerate(("cal", "test")):
                ax[j].plot(grid, curves[m][s], color=c, label=m)
        for j, s in enumerate(("cal (2016-21)", "test (2022-23)")):
            ax[j].set_title(f"JEE exam marks, {s}"); ax[j].set_xlabel("abstention threshold (MCQ and multi)")
        ax[0].set_ylabel("total marks"); ax[1].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(f"{out}/jee_abstain.png", dpi=150)
    except ImportError:
        pass
    print("\n".join(L))


if __name__ == "__main__":
    main(*sys.argv[1:3])
