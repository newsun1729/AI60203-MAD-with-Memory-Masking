"""E6 real validation on the test split: Select-or-Debate vs baselines, measured accuracy and tokens.

python -m madmm.e6_eval <e6_dir> <sod_outputs_glob> <out_md>
"""
import json
import sys
from collections import Counter, defaultdict

import numpy as np

from madmm import analysis as A
from madmm import core

ROOT = core.ROOT
FIX = None  # optional (answer, text, query) -> (answer, how) applied to MMLU-Pro answers (lenient regrade audit)


def ans_list(rec, d, query=None):
    if not (rec and rec.get("samples")):
        return []
    out = [core.parse_response(s["text"], d)["answer"] for s in rec["samples"]]
    if FIX and d == "mmlu_pro" and query is not None:
        out = [FIX(a, s["text"], query)[0] for a, s in zip(out, rec["samples"])]
    return out


def toks(rec):
    return rec["n_in"] * len(rec["samples"]) + sum(s["n_out"] for s in rec["samples"]) if rec and rec.get("samples") else 0


def wvote(answers, weights, d):
    sc = defaultdict(float); rep = {}
    for a, w in zip(answers, weights):
        if a in ("", None):
            continue
        c = core.canon(a, d); sc[c] += w; rep.setdefault(c, a)
    return rep[max(sc, key=sc.get)] if sc else ""


def main(e6, glob_, out_md):
    plan = json.load(open(f"{e6}/e6_plan.json")); scores = json.load(open(f"{e6}/e6_scores.json"))
    per = json.load(open(ROOT / "results/main/e2_per_question.json"))
    pool = A.load_pool(str(ROOT / "results/main/pool/*.jsonl"), keep_text=FIX is not None)
    if FIX:
        for P in pool.values():
            if P["dataset"] == "mmlu_pro":
                for s_ in P["samples"]:
                    s_["answer"] = FIX(s_["answer"], s_.get("text"), P["query"])[0]
    recs = {r["rid"]: r for r in A.iter_records(glob_)}
    for r in A.iter_records(str(ROOT / "results/main/mad/*.jsonl")):
        recs[r["rid"]] = r
    pt = {}
    for r in A.iter_records(str(ROOT / "results/e3k/out/ptrue/*.jsonl")):
        _, k, i = r["rid"].split("|")
        if int(i) < 3:
            pt[k] = pt.get(k, 0) + r["n_in"] + 1
    pg = {r["rid"].split("|", 1)[1]: toks(r) for r in A.iter_records(str(ROOT / "results/e3k/out/program/*.jsonl"))}
    keys = sorted(plan["SoD-full-acc"])
    res = defaultdict(dict); tok = defaultdict(dict); missing = Counter()
    for k in keys:
        P = pool[k]; d = P["dataset"]; gold = P["gold"]; S = P["samples"]
        r1 = sum(s["n_in"] + s["n_out"] for s in S[:3])
        r1_ans = [s["answer"] for s in S[:3]]
        for m in ("MAD", "MAD-M2(S)", "MAD-M2(O)", "SC-8", "CoT-SC", "CW-vote(6)", "Vote-R1(3)"):
            res[m][k], tok[m][k] = per[k][m]
        if FIX and d == "mmlu_pro":  # re-score MAD with the same lenient mapping
            a2 = ans_list(recs.get(f"mad|{k}"), d, P["query"])
            res["MAD"][k] = core.grade(A.vote_answer([{"answer": a} for a in a2], d), gold, d) if a2 else 0.0
        for name in ("SoD-full-acc", "SoD-free-cheap"):
            act, arg = plan[name][k]
            sc_key = "s_full" if "full" in name else "s_free"
            w1 = [scores[k][i][sc_key] or 0.0 for i in range(3)]
            cost = r1 + ((pt.get(k, 0) + pg.get(k, 0)) if "full" in name else 0)
            variants = {}
            if act in ("stop", "select"):
                variants["last"] = variants["allvote"] = variants["wvote"] = S[arg]["answer"]
                if name == "SoD-full-acc":
                    variants["tags"] = S[arg]["answer"]
            elif act == "resolve":
                a2 = [s["answer"] for s in S[3:6]]
                variants["last"] = A.vote_answer([{"answer": a} for a in a2], d)
                variants["allvote"] = A.vote_answer([{"answer": a} for a in r1_ans + a2], d)
                variants["wvote"] = wvote(r1_ans + a2, w1 + [np.mean(w1)] * 3, d)
                cost += sum(s["n_in"] + s["n_out"] for s in S[3:6])
            else:
                rid = f"mad|{k}" if arg == [0, 1, 2] else f"sod|{k}|{''.join(map(str, arg))}"
                rec = recs.get(rid)
                if not rec:
                    missing[name] += 1
                a2 = ans_list(rec, d, P["query"])
                variants["last"] = A.vote_answer([{"answer": a} for a in a2], d) if a2 else ""
                variants["allvote"] = A.vote_answer([{"answer": a} for a in r1_ans + a2], d) if a2 else ""
                wk = np.mean([w1[i] for i in arg]) if arg else np.mean(w1)
                variants["wvote"] = wvote(r1_ans + a2, w1 + [wk] * len(a2), d)
                cost += toks(rec)
                if name == "SoD-full-acc":
                    tr = recs.get(f"sodtag|{k}")
                    if not tr:
                        missing["tags"] += 1
                    at = ans_list(tr, d, P["query"])
                    variants["tags"] = A.vote_answer([{"answer": a} for a in at], d) if at else ""
            for v, a in variants.items():
                # the method aggregates with a confidence-weighted vote over both rounds (Plan, step 3); others are ablations
                lab = name if v == "wvote" else f"{name} [{ {'allvote': 'ablation: plain vote, both rounds', 'last': 'ablation: last-round vote', 'tags': 'ablation: confidence tags, no mask, last-round vote'}[v]}]"
                res[lab][k] = core.grade(a, gold, d)
                tok[lab][k] = cost if v != "tags" else cost - 0  # same order of cost
    if out_md is None:
        return res
    L = ["# E6. Select-or-Debate, real runs (Qwen2.5-7B, test split, 2,300 questions)", "",
         "Policies and thresholds chosen on the cal split only. Tokens = measured input+output per question, including "
         "P(True) and program passes for the 'full' combiner.", "",
         f"Missing round-2 records: {dict(missing)}", "",
         "| Method | accuracy % [95% CI] | tokens/q | Δ vs MAD (pp) [95% CI] | McNemar p |", "|---|---|---|---|---|"]
    mad = np.array([res["MAD"][k] for k in keys])
    order = ["MAD", "MAD-M2(S)", "MAD-M2(O)", "SC-8", "CoT-SC", "CW-vote(6)", "Vote-R1(3)"] + sorted(m for m in res if m.startswith("SoD"))
    pv = {}
    for m in order:
        v = np.array([res[m][k] for k in keys]); t = np.mean([tok[m][k] for k in keys])
        _, lo, hi = A.bootstrap_ci(v)
        if m == "MAD":
            L.append(f"| {m} | {100*v.mean():.1f} [{100*lo:.1f}, {100*hi:.1f}] | {t:.0f} | – | – |"); continue
        dd = A.paired_diff(v, mad); pv[m] = dd["mcnemar_p"]
        L.append(f"| {m} | {100*v.mean():.1f} [{100*lo:.1f}, {100*hi:.1f}] | {t:.0f} | {100*dd['diff']:+.1f} "
                 f"[{100*dd['lo']:+.1f}, {100*dd['hi']:+.1f}] | {dd['mcnemar_p']:.3g} |")
    L += ["", "## Pre-registered primary comparisons 3-4 (Select-or-Debate vs confidence-weighted vote, vs M2), Holm over 6", "",
          "| Comparison | Δ (pp) [95% CI] | A-only / B-only | McNemar p | Holm p |", "|---|---|---|---|---|"]
    cmp = {}
    for a in ("SoD-full-acc", "SoD-free-cheap"):
        for b in ("CW-vote(6)", "MAD-M2(S)", "MAD-M2(O)"):
            if b not in res:
                res[b] = {k: per[k][b][0] for k in keys}
            cmp[(a, b)] = A.paired_diff([res[a][k] for k in keys], [res[b][k] for k in keys])
    hp = A.holm({ab: d["mcnemar_p"] for ab, d in cmp.items()})
    for (a, b), d in cmp.items():
        L.append(f"| {a} vs {b} | {100*d['diff']:+.1f} [{100*d['lo']:+.1f}, {100*d['hi']:+.1f}] | {d['a_only']}/{d['b_only']} | "
                 f"{d['mcnemar_p']:.3g} | {hp[(a, b)]:.3g} |")
    L.append("")
    # by dataset
    L += ["## By dataset (accuracy %)", "", "| Method | " + " | ".join(sorted({pool[k]['dataset'] for k in keys})) + " |",
          "|---" * (1 + len({pool[k]['dataset'] for k in keys})) + "|"]
    for m in ["MAD", "MAD-M2(S)", "MAD-M2(O)", "SC-8", "CW-vote(6)", "SoD-full-acc", "SoD-free-cheap"]:
        cells = []
        for d in sorted({pool[k]["dataset"] for k in keys}):
            ks = [k for k in keys if pool[k]["dataset"] == d]
            cells.append(f"{100*np.mean([res[m][k] for k in ks]):.1f}")
        L.append(f"| {m} | " + " | ".join(cells) + " |")
    open(out_md, "w").write("\n".join(L) + "\n")
    json.dump({m: res[m] for m in res}, open(out_md.replace(".md", "_perq.json"), "w"))
    print("\n".join(L))


if __name__ == "__main__":
    main(*sys.argv[1:4])
