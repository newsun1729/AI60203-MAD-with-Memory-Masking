"""JEEBench results: CoT / SC / MAD / M2(O) / M2(S), accuracy (official partial credit) and exam marks.

python -m madmm.report_jee <pool.jsonl> <stage1.jsonl> <m2s.jsonl> <out_md>
Final answer of a debate = majority over the 3 round-2 answers (first seen wins ties), abstentions ('None')
are votes too, as in the repo. Splits: cal = 2016-2021, test = 2022-2023 (JEEBench convention).
"""
import json
import sys
from collections import Counter

import numpy as np

from madmm import jee
from madmm.analysis import bootstrap_ci, paired_diff


def vote(answers):
    c = Counter(answers)
    best = max(c.values())
    return next(a for a in answers if c[a] == best)


def load(path):
    out = {}
    for line in open(path):
        r = json.loads(line)
        out[r["rid"]] = r
    return out


def main(pool_p, s1_p, m2s_p, out_md):
    K = jee.by_key()
    recs = {**load(pool_p), **load(s1_p), **load(m2s_p)}
    keys = sorted(K)
    rows = {m: {} for m in ["CoT", "SC-3 (R1 vote)", "SC-8", "MAD", "M2(O)", "M2(S)"]}
    toks = {m: [] for m in rows}
    for k in keys:
        d = K[k]
        P = recs[f"pool|{k}"]["samples"]
        pa = [jee.parse(s["text"], d["type"]) for s in P]
        rows["CoT"][k] = pa[0]; toks["CoT"].append(P[0]["n_out"])
        rows["SC-3 (R1 vote)"][k] = vote(pa[:3]); toks["SC-3 (R1 vote)"].append(sum(s["n_out"] for s in P[:3]))
        rows["SC-8"][k] = vote(pa); toks["SC-8"].append(sum(s["n_out"] for s in P))
        r1 = sum(s["n_out"] for s in P[:3])
        for m, pre in [("MAD", "mad"), ("M2(O)", "m2o"), ("M2(S)", "m2s")]:
            r = recs.get(f"{pre}|{k}")
            if not r or not r.get("samples"):
                rows[m][k] = "None"; continue
            rows[m][k] = vote([jee.parse(s["text"], d["type"]) for s in r["samples"]])
            extra = sum(recs.get(f"m2s_eval|{k}|{i}", {"samples": [{"n_out": 0}]})["samples"][0]["n_out"]
                        for i in range(3)) if m == "M2(S)" else 0
            toks[m].append(r1 + extra + sum(s["n_out"] for s in r["samples"]))
    L = ["# JEEBench (Qwen2.5-7B-Instruct-AWQ, 515 questions)\n",
         "Accuracy = official partial-credit score (%), Marks = JEE-Advanced exam marks summed per split "
         "(max 3/4 per question; negative marking on MCQ / multi). 95% bootstrap CIs.\n",
         "| Method | Acc all | Acc test (22-23) | Marks cal | Marks test | Abstain % | Tokens/q |", "|---|---|---|---|---|---|---|"]
    for m, ans in rows.items():
        acc = np.array([jee.accuracy_score(K[k]["gold"], ans[k], K[k]["type"]) for k in keys])
        te = np.array([jee.split(K[k]) == "test" for k in keys])
        mk = np.array([jee.exam_marks(K[k]["gold"], ans[k], K[k]["type"]) for k in keys])
        _, lo, hi = bootstrap_ci(acc)
        _, lo2, hi2 = bootstrap_ci(acc[te])
        ab = np.mean([ans[k] == "None" for k in keys])
        L.append(f"| {m} | {100*acc.mean():.1f} [{100*lo:.1f}, {100*hi:.1f}] | {100*acc[te].mean():.1f} "
                 f"[{100*lo2:.1f}, {100*hi2:.1f}] | {mk[~te].sum():.0f} | {mk[te].sum():.0f} | {100*ab:.1f} | "
                 f"{np.mean(toks[m]):.0f} |")
    L += ["", "## Paired comparisons (strict correctness, all 515)", "",
          "| Comparison | Diff (pts) | 95% CI | McNemar p |", "|---|---|---|---|"]
    strict = {m: np.array([jee.is_correct(K[k]["gold"], a[k], K[k]["type"]) for k in keys]) for m, a in rows.items()}
    for a, b in [("M2(O)", "MAD"), ("M2(S)", "MAD"), ("MAD", "SC-3 (R1 vote)"), ("SC-8", "MAD")]:
        r = paired_diff(strict[a], strict[b])
        L.append(f"| {a} − {b} | {100*r['diff']:+.1f} | [{100*r['lo']:+.1f}, {100*r['hi']:+.1f}] | {r['mcnemar_p']:.3g} ({r['a_only']}/{r['b_only']}) |")
    L += ["", "## By question type (accuracy %)", "", "| Method | " + " | ".join(sorted(jee.PREFIX)) + " |",
          "|---" * (len(jee.PREFIX) + 1) + "|"]
    for m, ans in rows.items():
        cells = []
        for t in sorted(jee.PREFIX):
            ks = [k for k in keys if K[k]["type"] == t]
            cells.append(f"{100*np.mean([jee.accuracy_score(K[k]['gold'], ans[k], t) for k in ks]):.1f}")
        L.append(f"| {m} | " + " | ".join(cells) + " |")
    open(out_md, "w").write("\n".join(L) + "\n")
    json.dump(rows, open(out_md.replace(".md", "_answers.json"), "w"))
    print("\n".join(L))


if __name__ == "__main__":
    main(*sys.argv[1:5])
