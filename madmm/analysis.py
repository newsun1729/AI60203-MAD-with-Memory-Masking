"""Loading, grading and statistics over engine outputs (CPU only)."""
from __future__ import annotations

import glob
import json
import math
from collections import Counter, defaultdict

import numpy as np

from madmm import core
from madmm.engine import unb64


# --------------------------------------------------------------------------- loading
def iter_records(pattern: str):
    for p in sorted(glob.glob(pattern)):
        with open(p) as f:
            for line in f:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def items_by_key():
    return {core.qkey(d, it): (d, it) for d, it in core.core_set()}


def signals_from_sample(s: dict) -> dict:
    """Per-answer confidence signals computable from the saved log-probs (no GPU)."""
    out = {"n_out": s["n_out"], "finish": s["finish"], "repo_ppl": s.get("repo_ppl"), "mean_lp": s.get("mean_lp")}
    if "lp" in s:
        lp, topk = unb64(s["lp"]), unb64(s["topk"])
        conf = -topk  # DeepConf token confidence (higher = more confident)
        out["mean_conf"] = float(np.mean(conf)) if len(conf) else float("nan")
        w = 64 if len(conf) >= 64 else max(1, len(conf))
        if len(conf):
            grp = np.convolve(conf, np.ones(w) / w, mode="valid")
            out["lowest_group_conf"] = float(grp.min())
            out["tail_conf"] = float(np.mean(conf[-256:]))
            out["bottom10_conf"] = float(np.mean(np.sort(grp)[: max(1, len(grp) // 10)]))
            out["min_lp"] = float(np.nanmin(lp))
        else:
            out.update(lowest_group_conf=float("nan"), tail_conf=float("nan"), bottom10_conf=float("nan"),
                       min_lp=float("nan"))
    return out


def load_pool(pattern: str, keep_text: bool = True) -> dict:
    """qkey -> {'dataset','gold','samples':[{text?,answer,parse,correct,canon,signals...}]}"""
    ibk = items_by_key()
    pool = {}
    for rec in iter_records(pattern):
        key = rec["rid"].split("|", 1)[1]
        d, it = ibk[key]
        smps = []
        for s in rec["samples"]:
            p = core.parse_response(s["text"], d)
            row = {"answer": p["answer"], "parse": p["parse"], "think": p["think"] if keep_text else None,
                   "correct": core.grade(p["answer"], it["answer"], d), "canon": core.canon(p["answer"], d),
                   "n_in": rec["n_in"]}
            row.update(signals_from_sample(s))
            if keep_text:
                row["text"] = s["text"]
            smps.append(row)
        pool[key] = {"dataset": d, "gold": it["answer"], "samples": smps, "query": it["query"]}
    return pool


# --------------------------------------------------------------------------- aggregation
def vote_answer(samples, dataset):
    """Repo majority vote (first-seen wins ties) -> the voted raw answer string."""
    flag, ans = core.vote([s["answer"] for s in samples], dataset)
    # if_reach_consensus returns the *processed* answer; map back to a raw answer with that canon
    for s in samples:
        if core.canon(s["answer"], dataset) == ans:
            return s["answer"]
    return samples[0]["answer"] if samples else ""


def graded_vote(samples, dataset, gold):
    return core.grade(vote_answer(samples, dataset), gold, dataset)


def weighted_vote(samples, dataset, gold, weight_key="mean_conf", temp=1.0):
    """Confidence-weighted vote (CISC-style softmax weights over the chosen signal)."""
    if not samples:
        return 0.0
    w = np.array([s.get(weight_key, 0.0) for s in samples], dtype=float)
    w = np.nan_to_num(w, nan=np.nanmin(w) if np.isfinite(w).any() else 0.0)
    w = np.exp((w - w.max()) / temp)
    score = defaultdict(float); rep = {}
    for s, wi in zip(samples, w):
        c = s["canon"]
        score[c] += wi; rep.setdefault(c, s["answer"])
    best = max(score, key=score.get)
    return core.grade(rep[best], gold, dataset)


def select_best(samples, dataset, gold, key="repo_ppl"):
    """Return the single highest-scoring answer (no second round)."""
    best = max(samples, key=lambda s: (s.get(key) if s.get(key) is not None and not math.isnan(s.get(key)) else -1e9))
    return best["correct"]


# --------------------------------------------------------------------------- statistics
def bootstrap_ci(x, n_boot=10_000, seed=0, alpha=0.05):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    m = x[idx].mean(1)
    return float(x.mean()), float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))


def paired_diff(a, b, n_boot=10_000, seed=0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    mean, lo, hi = bootstrap_ci(d, n_boot, seed)
    n01 = int(((a == 0) & (b == 1)).sum()); n10 = int(((a == 1) & (b == 0)).sum())
    from scipy.stats import binomtest
    p = binomtest(n10, n10 + n01, 0.5).pvalue if (n10 + n01) else 1.0
    return {"diff": mean, "lo": lo, "hi": hi, "a_only": n10, "b_only": n01, "mcnemar_p": p}


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items); out = {}; run = 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p)); out[k] = run
    return out
