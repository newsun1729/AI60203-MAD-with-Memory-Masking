"""E11 (exploratory). Skip the debate when confident, mask the rest with the maths verifier.

Part 6 found that a detector is well used to skip the debate (Select-or-Debate v2 uses the maths verifier on maths), and
E10 (Part 5) found that the same verifier makes masking pay. Both help on maths; this checks whether they add up. It
uses existing records only: Qwen2.5-7B, the 1,493 maths questions of the old test split that E10 used, so it is
exploratory (that split was used before, by both parents).

Methods (round-1 answers are pool answers 0-2 for all of them; nothing is tuned here):
  MAD                 plain debate
  S                   E10's step mask: debate after cutting each answer at its first step the verifier scores < 0.5
  SoD2                Select-or-Debate v2 (full-acc), exactly as run in Part 6
  Verifier pick       no debate: the round-1 answer whose lowest step score is highest
  Verified agreement  no debate if all three answers agree and none has a step < 0.5; otherwise S
  SoD2 + S            SoD2's own action where it stops, selects or resolves; where it debates, S's debate instead

Tokens per question count round 1, the verifier's prefill over the three answers (as SoD2 counts it), the P(True) and
program checks SoD2 uses, and round 2 when it runs.

python -m madmm.e11   -> results/e11/results.md, results.json
"""
import json
from collections import Counter

import numpy as np

from madmm import analysis as A
from madmm import core
from madmm.e10 import THR
from madmm.e6_eval import toks, wvote

ROOT = core.ROOT
OUT = ROOT / "results/e11"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ctx = json.load(open(ROOT / "results/e10/contexts.json"))
    per = json.load(open(ROOT / "results/main/e2_per_question.json"))
    plan = json.load(open(ROOT / "results/e6v2/plan.json"))["SoD2-full-acc"]
    sc2 = json.load(open(ROOT / "results/e6v2/scores.json"))
    pool = A.load_pool(str(ROOT / "results/main/pool/*.jsonl"), keep_text=True)
    prm = {r["rid"]: r["step_p"] for r in A.iter_records(str(ROOT / "results/e5/prm.jsonl"))}
    recs = {}
    for g in ("results/main/mad/*.jsonl", "results/e6/out/*.jsonl", "results/e6v2/out/*.jsonl", "results/e10/out/*.jsonl"):
        for r in A.iter_records(str(ROOT / g)):
            recs[r["rid"]] = r
    pt, pg = {}, {}
    for r in A.iter_records(str(ROOT / "results/e3k/out/ptrue/*.jsonl")):
        _, k, i = r["rid"].split("|")
        if int(i) < 3:
            pt[k] = pt.get(k, 0) + r["n_in"] + 1
    for r in A.iter_records(str(ROOT / "results/e3k/out/program/*.jsonl")):
        pg[r["rid"].split("|", 1)[1]] = toks(r)

    keys = sorted(k for k in ctx if k in plan and k in per)
    acc = {m: [] for m in ("CoT", "SC-8", "MAD", "S", "SoD2", "Verifier pick", "Verified agreement", "SoD2 + S")}
    tok = {m: [] for m in acc}
    acts = Counter(); agree_skip = 0
    for k in keys:
        P = pool[k]; d = P["dataset"]; gold = P["gold"]; S = P["samples"]
        r1a = [s["answer"] for s in S[:3]]; r1 = sum(s["n_in"] + s["n_out"] for s in S[:3])
        minp = [min(prm[f"prm|{k}|{i}"]) for i in range(3)]
        vote = lambda a: A.vote_answer([{"answer": x} for x in a], d) if a else ""  # noqa: E731

        def r2(rid):
            rec = recs.get(rid)
            if not (rec and rec.get("samples")):
                return None, 0
            return [core.parse_response(s["text"], d)["answer"] for s in rec["samples"]], toks(rec)

        mad_ok, mad_tok = per[k]["MAD"]
        if ctx[k]["changed"]:
            a, t = r2(f"s|{k}"); s_ok = core.grade(vote(a), gold, d); s_r2 = t
        else:
            s_ok, s_r2 = mad_ok, mad_tok - r1
        s_tok = r1 + r1 + s_r2
        for m, ok, t in (("CoT", *per[k]["CoT"]), ("SC-8", *per[k]["SC-8"]), ("MAD", mad_ok, mad_tok), ("S", s_ok, s_tok)):
            acc[m].append(ok); tok[m].append(t)
        acc["Verifier pick"].append(core.grade(r1a[int(np.argmax(minp))], gold, d)); tok["Verifier pick"].append(2 * r1)
        agree = len({core.canon(x, d) for x in r1a}) == 1 and r1a[0] not in ("", None) and min(minp) >= THR
        agree_skip += agree
        acc["Verified agreement"].append(core.grade(r1a[0], gold, d) if agree else s_ok)
        tok["Verified agreement"].append(2 * r1 if agree else s_tok)
        # SoD2 exactly as in Part 6, and the same with its debates replaced by S's debate
        act, arg = plan[k]; acts[act] += 1
        w1 = [sc2[k][i]["s_v2full"] or 0.0 for i in range(3)]
        cost = r1 + pt.get(k, 0) + pg.get(k, 0) + r1
        if act in ("stop", "select"):
            ans = S[arg]["answer"]; ok = core.grade(ans, gold, d); acc["SoD2"].append(ok); acc["SoD2 + S"].append(ok)
            tok["SoD2"].append(cost); tok["SoD2 + S"].append(cost)
        elif act == "resolve":
            ans = wvote(r1a + [s["answer"] for s in S[3:6]], w1 + [np.mean(w1)] * 3, d)
            c = cost + sum(s["n_in"] + s["n_out"] for s in S[3:6]); ok = core.grade(ans, gold, d)
            acc["SoD2"].append(ok); acc["SoD2 + S"].append(ok); tok["SoD2"].append(c); tok["SoD2 + S"].append(c)
        else:
            rid = f"mad|{k}" if arg == [0, 1, 2] else f"sod|{k}|{''.join(map(str, arg))}"
            a2, t2 = r2(rid); a2 = a2 or []
            wk = np.mean([w1[i] for i in arg]) if arg else np.mean(w1)
            acc["SoD2"].append(core.grade(wvote(r1a + a2, w1 + [wk] * len(a2), d), gold, d)); tok["SoD2"].append(cost + t2)
            acc["SoD2 + S"].append(s_ok); tok["SoD2 + S"].append(cost + s_r2)

    acc = {m: np.array(v, float) for m, v in acc.items()}
    ds = np.array([pool[k]["dataset"] for k in keys])
    L = ["# E11 (exploratory): skip when confident, mask the rest with the maths verifier", "",
         f"Qwen2.5-7B, the {len(keys)} maths questions of the old test split used by E10 (GSM8K, MATH, AIME). Existing records "
         "only; nothing tuned. Exploratory: this split was used before by both parents (Part 6 and E10). Accuracy %.", "",
         "| Method | accuracy [95% CI] | GSM8K | MATH | AIME | tokens per question | debates run |", "|---|---|---|---|---|---|---|"]
    ran = {"CoT": 0, "SC-8": 0, "MAD": 1, "S": 1, "Verifier pick": 0, "Verified agreement": 1 - agree_skip / len(keys),
           "SoD2": acts["debate"] / len(keys), "SoD2 + S": acts["debate"] / len(keys)}
    lab = {"CoT": "Single answer", "SC-8": "Vote of 8", "MAD": "Plain debate (MAD)", "S": "S: step mask (E10)",
           "SoD2": "Select-or-Debate v2 (Part 6)", "Verifier pick": "Verifier picks one of 3 (no debate)",
           "Verified agreement": "Skip if all 3 agree and pass the verifier; else S", "SoD2 + S": "Select-or-Debate v2, with S for its debates"}
    res = {}
    for m in lab:
        x = acc[m]; _, lo, hi = A.bootstrap_ci(x)
        cells = [100 * x[np.isin(ds, g)].mean() for g in (["gsm8k"], ["math"], ["aime24", "aime25"])]
        res[m] = {"acc": 100 * x.mean(), "ci": [100 * lo, 100 * hi], "tok": float(np.mean(tok[m])), "debated": 100 * ran[m]}
        L.append(f"| {lab[m]} | {100*x.mean():.1f} [{100*lo:.1f}, {100*hi:.1f}] | " + " | ".join(f"{c:.1f}" for c in cells)
                 + f" | {np.mean(tok[m]):,.0f} | {100*ran[m]:.0f}% |")
    L += ["", "## Paired differences (bootstrap 95% CI; McNemar p; no correction, exploratory)", "",
          "| Comparison | difference (points) [95% CI] | p |", "|---|---|---|"]
    cmp = {}
    for a, b in [("SoD2 + S", "MAD"), ("SoD2 + S", "SoD2"), ("SoD2 + S", "S"), ("SoD2 + S", "SC-8"), ("Verified agreement", "S"),
                 ("Verifier pick", "S"), ("Verifier pick", "MAD"), ("SoD2", "S")]:
        dd = A.paired_diff(acc[a], acc[b])
        cmp[f"{a} vs {b}"] = {"diff": 100 * dd["diff"], "ci": [100 * dd["lo"], 100 * dd["hi"]], "p": dd["mcnemar_p"]}
        L.append(f"| {lab[a]} − {lab[b]} | {100*dd['diff']:+.1f} [{100*dd['lo']:+.1f}, {100*dd['hi']:+.1f}] | {dd['mcnemar_p']:.2g} |")
    L += ["", f"SoD2 actions on these questions: " + ", ".join(f"{a} {v} ({100*v/len(keys):.0f}%)" for a, v in sorted(acts.items()))
          + f". Verified agreement skips {agree_skip} questions ({100*agree_skip/len(keys):.0f}%)."]
    json.dump({"n": len(keys), "methods": res, "cmp": cmp, "sod2_actions": dict(acts), "agree_skip": agree_skip},
              open(OUT / "results.json", "w"), indent=1)
    open(OUT / "results.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
