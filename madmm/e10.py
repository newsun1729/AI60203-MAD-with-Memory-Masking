"""E10. Step-level masking with a maths verifier (pre-registered: notes/preregistration_e9_e10.md).

Qwen2.5-7B, maths questions of the old test split (GSM8K, MATH, AIME). Round-1 agents are pool answers 0-2, the same
answers the earlier runs of plain debate (MAD), M2(O) and M2(S) used. Each of these answers was already scored step by
step by Qwen2.5-Math-PRM-7B (results/e5/prm.jsonl; steps = the reasoning split on blank lines, plus a final-answer step).

Two new masks. The threshold is fixed in advance at 0.5 (a step is "bad" when the verifier gives it P(correct) < 0.5);
nothing is tuned.
  V (answer level)  hide an answer if any of its steps is bad. This is the paper's kind of masking with a better detector.
  S (step level)    keep each answer up to its first bad step and hide the rest, including its final answer. An answer
                    whose first step is bad is hidden; an answer with no bad step is shown whole.
If every answer is hidden, the agent gets the plain chain-of-thought prompt (the repo's behaviour for an empty memory).
Only contexts that differ from plain debate are generated. Everywhere else the context is identical to MAD's, so MAD's
existing record is used.

python -m madmm.e10 build   -> results/e10/jobs.jsonl, results/e10/contexts.json
python -m madmm.e10 eval    -> results/e10/results.md, results/e10/results.json
"""
import json
import sys
from collections import Counter, defaultdict

import numpy as np

from madmm import analysis as A
from madmm import core
from madmm.build_round2 import read_pool
from madmm.prm import steps_of

ROOT = core.ROOT
E10 = ROOT / "results/e10"
THR = 0.5
MATHS = ("gsm8k", "math", "aime24", "aime25")
NOTE = "(The rest of this solution was removed because a checker judged its next step to be wrong.)"


def contexts():
    pool = read_pool(str(ROOT / "results/main/pool/*.jsonl"))
    prm = {r["rid"]: r["step_p"] for r in A.iter_records(str(ROOT / "results/e5/prm.jsonl"))}
    out, missing = {}, 0
    for k, (d, it, agents) in sorted(pool.items()):
        if d not in MATHS or core.split_of(k) != "test":
            continue
        sp = [prm.get(f"prm|{k}|{i}") for i in range(3)]
        if any(x is None for x in sp):
            missing += 1
            continue
        mems = [a["mem"] for a in agents]
        if any(len(steps_of(m["think"], m["answer"])) != len(p) for m, p in zip(mems, sp)):
            missing += 1  # the verifier cut the middle of an over-long answer, so steps and scores do not line up
            continue
        V, S, first_bad = [], [], []
        for m, p in zip(mems, sp):
            st = steps_of(m["think"], m["answer"])
            bad = [j for j, x in enumerate(p) if x < THR]
            if not bad:
                V.append(m); S.append(m); first_bad.append(None)
                continue
            j = bad[0]; first_bad.append(j)
            if j > 0:
                S.append({"think": "\n\n".join(st[:j]) + "\n\n" + NOTE, "answer": "(removed)"})
        out[k] = {"d": d, "query": it["query"], "first_bad": first_bad, "n_steps": [len(p) for p in sp],
                  "changed": any(j is not None for j in first_bad), "V": V, "S": S}
    return out, missing


def build():
    E10.mkdir(parents=True, exist_ok=True)
    C, missing = contexts()
    jobs = []
    for k, c in C.items():
        if c["changed"]:
            jobs.append({"rid": f"v|{k}", "prompt": core.debate_prompt(c["query"], c["V"]), "n": 3, "max_tokens": 4096})
            jobs.append({"rid": f"s|{k}", "prompt": core.debate_prompt(c["query"], c["S"]), "n": 3, "max_tokens": 4096})
    with open(E10 / "jobs.jsonl", "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    slim = {k: {x: c[x] for x in ("d", "first_bad", "n_steps", "changed")} | {"V_kept": len(c["V"]), "S_kept": len(c["S"])}
            for k, c in C.items()}
    json.dump(slim, open(E10 / "contexts.json", "w"))
    n = Counter((c["d"], c["changed"]) for c in C.values())
    print("questions", len(C), "excluded (no usable verifier scores)", missing, "changed", sum(c["changed"] for c in C.values()))
    print(sorted(n.items()))
    print("jobs", len(jobs), "->", E10 / "jobs.jsonl")


def paired(a, b, n=10000, seed=0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    i = np.random.default_rng(seed).integers(0, len(a), (n, len(a)))
    d = (a[i] - b[i]).mean(1)
    only_a, only_b = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    from scipy.stats import binomtest
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return {"diff": 100 * float((a - b).mean()), "ci": [100 * float(np.percentile(d, 2.5)), 100 * float(np.percentile(d, 97.5))],
            "a_only": only_a, "b_only": only_b, "p": float(p)}


def evaluate():
    ctx = json.load(open(E10 / "contexts.json"))
    E2 = json.load(open(ROOT / "results/main/e2_per_question.json"))
    ibk = A.items_by_key()
    new = defaultdict(dict)
    for rec in A.iter_records(str(E10 / "out/*.jsonl")):
        kind, k = rec["rid"].split("|", 1)
        d, it = ibk[k]
        ans = [{"answer": core.parse_response(s["text"], d)["answer"]} for s in rec["samples"]]
        new[kind][k] = core.grade(A.vote_answer(ans, d), it["answer"], d)
    ks = sorted(k for k, c in ctx.items() if k in E2 and (not c["changed"] or (k in new["v"] and k in new["s"])))
    dropped = sorted(k for k, c in ctx.items() if c["changed"] and not (k in new["v"] and k in new["s"]))
    col = {m: np.array([E2[k][m][0] for k in ks]) for m in ("MAD", "MAD-M2(O)", "MAD-M2(S)", "SC-8", "CoT")}
    col["V"] = np.array([new["v"][k] if ctx[k]["changed"] else E2[k]["MAD"][0] for k in ks])
    col["S"] = np.array([new["s"][k] if ctx[k]["changed"] else E2[k]["MAD"][0] for k in ks])
    tests = {"S vs MAD": paired(col["S"], col["MAD"]), "S vs V": paired(col["S"], col["V"]), "V vs MAD": paired(col["V"], col["MAD"])}
    order = sorted(tests, key=lambda t: tests[t]["p"])  # Holm over the three pre-registered tests
    run = 0.0
    for i, t in enumerate(order):
        run = max(run, min(1.0, (3 - i) * tests[t]["p"])); tests[t]["holm"] = run
    ref = {"M2(O) vs MAD": paired(col["MAD-M2(O)"], col["MAD"]), "M2(S) vs MAD": paired(col["MAD-M2(S)"], col["MAD"]),
           "S vs SC-8": paired(col["S"], col["SC-8"])}
    ch = np.array([ctx[k]["changed"] for k in ks])
    L = ["# E10: step-level masking with a maths verifier (pre-registered)", "",
         f"Qwen2.5-7B, old test split, maths ({len(ks)} questions; {int(ch.sum())} where a mask changes the context; "
         f"{len(dropped)} dropped for missing records). Verifier threshold 0.5, fixed in advance. Accuracy %.", "",
         "| Method | all maths | GSM8K | MATH | AIME | questions a mask changes |", "|---|---|---|---|---|---|"]
    names = [("CoT", "Single answer"), ("SC-8", "Vote of 8"), ("MAD", "Plain debate (MAD)"), ("MAD-M2(O)", "M²(O), paper"),
             ("MAD-M2(S)", "M²(S), paper"), ("V", "V: hide answers with a bad step"), ("S", "S: keep steps before the first bad one")]
    ds = np.array([ctx[k]["d"] for k in ks])
    for m, lab in names:
        x = col[m]
        cells = [100 * x.mean()] + [100 * x[np.isin(ds, g)].mean() for g in (["gsm8k"], ["math"], ["aime24", "aime25"])] + [100 * x[ch].mean()]
        L.append(f"| {lab} | " + " | ".join(f"{v:.1f}" for v in cells) + " |")
    L += ["", "## Pre-registered tests (paired bootstrap 95% CI; exact McNemar p; Holm over the three)", "",
          "| Test | difference (points) [95% CI] | only A right | only B right | p | Holm p |", "|---|---|---|---|---|---|"]
    for t in ("S vs MAD", "S vs V", "V vs MAD"):
        r = tests[t]
        L.append(f"| {t} | {r['diff']:+.1f} [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}] | {r['a_only']} | {r['b_only']} | {r['p']:.3g} | {r['holm']:.3g} |")
    L += ["", "## For reference (not part of the tests)", "", "| Comparison | difference [95% CI] | p |", "|---|---|---|"]
    for t, r in ref.items():
        L.append(f"| {t} | {r['diff']:+.1f} [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}] | {r['p']:.3g} |")
    fb = Counter()
    for k in ks:
        for j, n in zip(ctx[k]["first_bad"], ctx[k]["n_steps"]):
            fb["no bad step" if j is None else "first step bad (hidden)" if j == 0 else
               "only the final answer bad" if j == n - 1 else "cut in the middle"] += 1
    L += ["", "## What the step mask did to the 3 answers per question", "", "| Answer | count |", "|---|---|"]
    L += [f"| {a} | {b} |" for a, b in fb.most_common()]
    json.dump({"n": len(ks), "n_changed": int(ch.sum()), "dropped": len(dropped), "acc": {m: 100 * float(col[m].mean()) for m in col},
               "acc_changed": {m: 100 * float(col[m][ch].mean()) for m in col}, "tests": tests, "reference": ref, "steps": dict(fb)},
              open(E10 / "results.json", "w"), indent=1)
    open(E10 / "results.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    {"build": build, "eval": evaluate}[sys.argv[1]]()
