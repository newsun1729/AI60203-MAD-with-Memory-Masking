"""Prior-work baselines for Select-or-Debate, computed offline from the answer pool and the MAD runs.

python -m madmm.e6_baselines results/e6/e6_baselines.md

- DOWN-style gate (Eo et al., 2025): agent 0 answers; if its confidence >= theta, return it, else run MAD.
  Our debate branch is plain MAD (the original also shows confidence scores to the debaters; our
  "confidence tags" ablation in E6 found that this changes little). theta and the confidence signal are tuned
  on the cal split.
- Agreement gate: return the round-1 answer if all three agents agree, else run MAD. No tuning.
- ESC (Li et al., 2024, early-stopping self-consistency): draw windows of w answers from the 8-answer pool and
  stop at the first window whose answers all agree; vote over everything drawn. w tuned on cal.
Thresholds are picked on cal twice: best accuracy at <= MAD's cost, and best accuracy at <= 60% of MAD's cost
(the same two budgets as the pre-registered Select-or-Debate policies). Everything is then scored on test.
"""
import json
import sys
from collections import defaultdict

import numpy as np

from madmm import analysis as A
from madmm import core

ROOT = core.ROOT
SIGS = ["repo_ppl", "mean_conf", "lowest_group_conf", "ptrue", "verbal"]  # single-answer confidence signals


def main(out_md):
    per = json.load(open(ROOT / "results/main/e2_per_question.json"))
    pool = A.load_pool(str(ROOT / "results/main/pool/*.jsonl"), keep_text=False)
    sig = defaultdict(dict)
    for r in json.load(open(ROOT / "results/e5/signals.json")):
        sig[r["key"]][r["i"]] = r
    sod = json.load(open(ROOT / "results/e6/e6_real_perq.json"))
    split = {k: per[k]["split"] for k in per}
    keys = {s: sorted(k for k in per if split[k] == s) for s in ("cal", "test")}
    stok = {k: [s["n_in"] + s["n_out"] for s in pool[k]["samples"]] for k in pool}
    # ptrue costs one extra prompt pass for agent 0 (input tokens + 1); approximate with that answer's length + query
    pt_cost = {}
    for r in A.iter_records(str(ROOT / "results/e3k/out/ptrue/*.jsonl")):
        _, k, i = r["rid"].split("|")
        if i == "0":
            pt_cost[k] = r["n_in"] + 1

    def grade(k, ans):
        return core.grade(ans, pool[k]["gold"], pool[k]["dataset"])

    def down(k, s, th):
        S = pool[k]["samples"]; v = sig[k].get(0, {}).get(s)
        extra = pt_cost.get(k, 0) if s == "ptrue" else 0
        if v is not None and v >= th:
            return grade(k, S[0]["answer"]), stok[k][0] + extra
        return per[k]["MAD"][0], per[k]["MAD"][1] + extra

    def agree_gate(k):
        S = pool[k]["samples"]; d = pool[k]["dataset"]
        c = {core.canon(s["answer"], d) for s in S[:3]}
        if len(c) == 1 and S[0]["answer"] not in ("", None):
            return grade(k, S[0]["answer"]), sum(stok[k][:3])
        return per[k]["MAD"]

    def esc(k, w):
        S = pool[k]["samples"]; d = pool[k]["dataset"]; n = 0
        while n < 8:
            win = S[n:n + w]; n += len(win)
            if len({core.canon(s["answer"], d) for s in win}) == 1 and win[0]["answer"] not in ("", None):
                break
        return grade(k, A.vote_answer(S[:n], d)), sum(stok[k][:n])

    def evaluate(f, ks):
        r = [f(k) for k in ks]
        return np.array([x[0] for x in r]), float(np.mean([x[1] for x in r]))

    mad_cost = {s: np.mean([per[k]["MAD"][1] for k in keys[s]]) for s in keys}
    cands = []  # (name, family, callable)
    for s in SIGS:
        vals = np.array([sig[k][0][s] for k in keys["cal"] if sig[k].get(0, {}).get(s) is not None])
        for th in np.unique(np.quantile(vals, np.linspace(0, 1, 41))):
            cands.append((f"DOWN-style gate ({s} >= {th:.3g})", "DOWN", lambda k, s=s, th=th: down(k, s, th)))
    for w in (2, 3, 4):
        cands.append((f"ESC, window {w}", "ESC", lambda k, w=w: esc(k, w)))
    cal = [(n, fam, f, *evaluate(f, keys["cal"])) for n, fam, f in cands]

    chosen = {"Agreement gate (stop if 3 agree, else MAD)": agree_gate}
    for fam in ("DOWN", "ESC"):
        for lab, budget in (("<= MAD cost", 1.0), ("<= 60% of MAD cost", 0.6)):
            ok = [c for c in cal if c[1] == fam and c[4] <= budget * mad_cost["cal"]]
            if ok:
                best = max(ok, key=lambda c: (c[3].mean(), -c[4]))
                chosen[f"{best[0]}, tuned for {lab}"] = best[2]

    T = keys["test"]
    mad = np.array([per[k]["MAD"][0] for k in T])
    rows = {}
    for n, f in chosen.items():
        rows[n] = evaluate(f, T)
    L = ["# Prior-work baselines for Select-or-Debate (Qwen2.5-7B, test split, 2,300 questions)", "",
         "Computed offline from the 8-answer pool and the MAD runs; tuned on the 567 cal questions only. "
         f"MAD costs {mad_cost['test']:.0f} tokens/q on test.", "",
         "| Method | accuracy % [95% CI] | tokens/q | Δ vs MAD (pp) [95% CI] | Δ vs SoD-full | Δ vs SoD-cheap |",
         "|---|---|---|---|---|---|"]
    full = np.array([sod["SoD-full-acc"][k] for k in T]); cheap = np.array([sod["SoD-free-cheap"][k] for k in T])
    out = {}
    for n, (v, t) in rows.items():
        _, lo, hi = A.bootstrap_ci(v)
        dm, df, dc = A.paired_diff(v, mad), A.paired_diff(full, v), A.paired_diff(cheap, v)
        out[n] = {"acc": 100 * v.mean(), "tok": t, "perq": dict(zip(T, v.tolist()))}
        L.append(f"| {n} | {100*v.mean():.1f} [{100*lo:.1f}, {100*hi:.1f}] | {t:.0f} | {100*dm['diff']:+.1f} "
                 f"[{100*dm['lo']:+.1f}, {100*dm['hi']:+.1f}] | {100*df['diff']:+.1f} [{100*df['lo']:+.1f}, {100*df['hi']:+.1f}] "
                 f"(p={df['mcnemar_p']:.2g}) | {100*dc['diff']:+.1f} [{100*dc['lo']:+.1f}, {100*dc['hi']:+.1f}] (p={dc['mcnemar_p']:.2g}) |")
    L += ["", "Δ vs SoD columns are SoD minus the baseline (positive = Select-or-Debate ahead). Exploratory, not pre-registered.", "",
          "## Cal-split frontier of the DOWN-style gate (best signal at each cost)", "",
          "| signal | threshold | cal accuracy | cal tokens/q |", "|---|---|---|---|"]
    for c in sorted((c for c in cal if c[1] == "DOWN"), key=lambda c: c[4])[::8]:
        sg, th = c[0][c[0].find("(") + 1:-1].split(" >= ")
        L.append(f"| {sg} | {th} | {100*c[3].mean():.1f} | {c[4]:.0f} |")
    open(out_md, "w").write("\n".join(L) + "\n")
    json.dump(out, open(out_md.replace(".md", ".json"), "w"))
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1])
