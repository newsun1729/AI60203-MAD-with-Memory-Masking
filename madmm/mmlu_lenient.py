"""MMLU-Pro lenient regrade (audit). The repo never asks for the option letter, so 15.6% of answers are the option's
text ("Lisa 2") and the repo grader scores them wrong. Lenient rule: if an answer is not a letter, map it to the
option whose text it matches (exact after normalisation, else a unique containment match); otherwise leave it.
Every method is re-scored with the same rule, so the comparison stays fair.

python -m madmm.mmlu_lenient <out_md>
"""
import re
import sys
from collections import Counter

import numpy as np

from madmm import analysis as A
from madmm import core

ROOT = core.ROOT
LETTER = re.compile(r"^\s*\(?([A-J])\)?(?:[.):\s]|$)")


def norm(s):
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", str(s))
    s = re.sub(r"\\boxed\{(.*)\}", r"\1", s)
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def options(query):
    return {m.group(1): m.group(2).strip() for m in re.finditer(r"^([A-J])\. (.*)$", query, re.M)}


def fix(answer, text, query):
    """-> (answer, how) with how in {'letter', 'exact', 'contain', 'unmapped'}"""
    m = LETTER.match(answer or "")
    if m:
        return m.group(1), "letter"
    cand = answer
    if not cand and text:
        t = re.findall(r"<answer>(.*?)</answer>", text, re.S)
        cand = t[-1] if t else ""
    c = norm(cand)
    m = LETTER.match(cand or "")
    if m:
        return m.group(1), "letter"
    if not c:
        return answer, "unmapped"
    opts = {k: norm(v) for k, v in options(query).items()}
    ex = [k for k, v in opts.items() if v == c]
    if len(ex) == 1:
        return ex[0], "exact"
    hits = [k for k, v in opts.items() if v and (v in c or (len(c) >= 3 and c in v))]
    if hits:
        best = max(hits, key=lambda k: len(opts[k]))
        if sum(len(opts[k]) == len(opts[best]) for k in hits) == 1:
            return best, "contain"
    return answer, "unmapped"


def vote(ans):
    return A.vote_answer([{"answer": a} for a in ans], "mmlu_pro")


def main(out_md):
    from madmm import e6_eval
    pool = A.load_pool(str(ROOT / "results/main/pool/*.jsonl"), keep_text=True)
    keys = sorted(k for k, P in pool.items() if P["dataset"] == "mmlu_pro")
    how = Counter()
    strict, len_ = {}, {}
    for k in keys:
        P = pool[k]
        for s in P["samples"]:
            s["lenient"], h = fix(s["answer"], s["text"], P["query"]); how[h] += 1
    recs = {}
    for d in ("mad", "m2o", "m2s"):
        for r in A.iter_records(str(ROOT / f"results/main/{d}/*.jsonl")):
            if r["rid"].split("|", 1)[1] in pool and r["rid"].split("|", 1)[1].startswith("mmlu_pro"):
                recs[r["rid"]] = r
    gold = {k: pool[k]["gold"] for k in keys}
    meth = {"CoT": lambda S, a: a[0], "Vote-R1(3)": lambda S, a: vote(a[:3]), "SC-8": lambda S, a: vote(a)}
    for m, f in meth.items():
        strict[m] = {k: core.grade(f(None, [s["answer"] for s in pool[k]["samples"]]), gold[k], "mmlu_pro") for k in keys}
        len_[m] = {k: core.grade(f(None, [s["lenient"] for s in pool[k]["samples"]]), gold[k], "mmlu_pro") for k in keys}
    r2how = Counter()
    for m, pre in (("MAD", "mad"), ("MAD-M2(O)", "m2o"), ("MAD-M2(S)", "m2s")):
        strict[m], len_[m] = {}, {}
        for k in keys:
            rec = recs.get(f"{pre}|{k}")
            texts = [s["text"] for s in rec["samples"]] if rec and rec.get("samples") else []
            a = [core.parse_response(t, "mmlu_pro")["answer"] for t in texts]
            fl = []
            for x, t in zip(a, texts):
                y, h = fix(x, t, pool[k]["query"]); fl.append(y); r2how[h] += 1
            strict[m][k] = core.grade(vote(a), gold[k], "mmlu_pro") if a else 0.0
            len_[m][k] = core.grade(vote(fl), gold[k], "mmlu_pro") if fl else 0.0
    # SoD (test split) re-scored through e6_eval with the same lenient mapping
    e6_eval.FIX = fix
    sod_l = e6_eval.main(str(ROOT / "results/e6"), str(ROOT / "results/e6/out/*.jsonl"), None)
    e6_eval.FIX = None
    sod_s = e6_eval.main(str(ROOT / "results/e6"), str(ROOT / "results/e6/out/*.jsonl"), None)
    test = [k for k in keys if core.split_of(k) == "test"]
    tot = sum(how.values())
    L = ["# MMLU-Pro lenient regrade (audit)", "",
         f"Pool answers (1,000 questions × 8): {dict(how)} — {100*(how['exact']+how['contain'])/tot:.1f}% of answers recovered "
         f"from option text, {100*how['unmapped']/tot:.1f}% still unmapped. Round-2 answers (MAD/M2): {dict(r2how)}.", "",
         "| Method | strict, all 1,000 | lenient, all 1,000 | Δ | strict, test | lenient, test |", "|---|---|---|---|---|---|"]
    for m in list(meth) + ["MAD", "MAD-M2(O)", "MAD-M2(S)"]:
        a, b = np.mean(list(strict[m].values())), np.mean(list(len_[m].values()))
        L.append(f"| {m} | {100*a:.1f} | {100*b:.1f} | {100*(b-a):+.1f} | {100*np.mean([strict[m][k] for k in test]):.1f} | "
                 f"{100*np.mean([len_[m][k] for k in test]):.1f} |")
    for m in ("SoD-full-acc", "SoD-free-cheap"):
        a = np.mean([sod_s[m][k] for k in test]); b = np.mean([sod_l[m][k] for k in test])
        L.append(f"| {m} | – | – | – | {100*a:.1f} | {100*b:.1f} |")
    L += ["", f"Test split: {len(test)} MMLU-Pro questions. Lenient MAD vs lenient SoD-full-acc on test: "
          f"{100*(np.mean([sod_l['SoD-full-acc'][k] for k in test]) - np.mean([len_['MAD'][k] for k in test])):+.1f} pp."]
    # effect on the overall E6 headline (all 2,300 test questions)
    allk = sorted(sod_l["MAD"])
    for m in ("SoD-full-acc", "SoD-free-cheap"):
        for lab, R in (("strict", sod_s), ("lenient", sod_l)):
            dd = A.paired_diff([R[m][k] for k in allk], [R["MAD"][k] for k in allk])
            L.append(f"- E6 full test split, {lab} MMLU-Pro grading: {m} − MAD = {100*dd['diff']:+.1f} "
                     f"[{100*dd['lo']:+.1f}, {100*dd['hi']:+.1f}], McNemar p = {dd['mcnemar_p']:.3g}")
    open(out_md, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1])
