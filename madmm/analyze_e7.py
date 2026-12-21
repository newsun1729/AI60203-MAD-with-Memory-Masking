"""E7 injected-error stress test (Qwen): does each method keep or drop a persuasive wrong memory?

python -m madmm.analyze_e7 <e7_dir> <out_md>
Reads <e7_dir>/inj_conds.json, inj_meta.json, out/injB.jsonl (MAD + scores + evals) and out/injC.jsonl (masked debates).
"""
import json
import sys
from collections import defaultdict

import numpy as np

from madmm import analysis as A
from madmm import core

METHODS = [("mad", "MAD"), ("m2o_sender", "M2(O), sender PPL (paper)"),
           ("m2o_receiver", "M2(O), receiver re-scored PPL"), ("m2s", "M2(S)")]


def main(e7, out_md):
    conds = json.load(open(f"{e7}/inj_conds.json"))
    meta = json.load(open(f"{e7}/inj_meta.json"))
    ibk = A.items_by_key()
    recs = {}
    for p in (f"{e7}/out/injB.jsonl", f"{e7}/out/injC.jsonl"):
        for r in A.iter_records(p):
            recs[r["rid"]] = r
    masks = {j["rid"]: j["mask"] for j in A.iter_records(f"{e7}/injC_jobs.jsonl")}
    acc = defaultdict(list); adopt = defaultdict(list); kept = defaultdict(list); agent_acc = defaultdict(list)
    by_slot = defaultdict(list)
    for k, c in conds.items():
        d, it = ibk[k]; gold = it["answer"]; tgt = core.canon(meta[k]["target"], d)
        for m, _ in METHODS:
            for cond in ("clean", "inj"):
                r = recs.get(f"{m}|{cond}|{k}")
                if not r or not r.get("samples"):
                    continue
                ans = [core.parse_response(s["text"], d)["answer"] for s in r["samples"]]
                v = core.grade(A.vote_answer([{"answer": a} for a in ans], d), gold, d)
                acc[(m, cond)].append(v)
                agent_acc[(m, cond)] += [core.grade(a, gold, d) for a in ans]
                adopt[(m, cond)].append(np.mean([core.canon(a, d) == tgt for a in ans]))
                if cond == "inj":
                    by_slot[(m, c["slot_was_correct"])].append(v)
                    if f"{m}|{cond}|{k}" in masks:
                        kept[m].append(bool(masks[f"{m}|{cond}|{k}"][c["slot"]]))
                    elif m == "mad":
                        kept[m].append(True)
    n = len(acc[("mad", "clean")])
    L = [f"# E7. Injected persuasive wrong answer (Qwen2.5-7B, {len(conds)} test questions)", "",
         "Memories = first 3 pool answers (clean) vs the same with one replaced by a confident, fluent solution ending in "
         "the pool's most common wrong answer (inj). The injected memory replaced a correct one in "
         f"{sum(c['slot_was_correct'] for c in conds.values())}/{len(conds)} questions.", "",
         "| Method | Acc clean | Acc inj | Δ (pp) [95% CI] | Agents adopting injected answer: clean → inj | Injected memory kept |",
         "|---|---|---|---|---|---|"]
    for m, name in METHODS:
        a, b = np.array(acc[(m, "clean")]), np.array(acc[(m, "inj")])
        if not len(a) or len(a) != len(b):
            L.append(f"| {name} | n/a ({len(a)}/{len(b)}) | | | | |"); continue
        dd = A.paired_diff(b, a)
        kp = f"{100*np.mean(kept[m]):.1f}%" if kept[m] else "–"
        L.append(f"| {name} | {100*a.mean():.1f} | {100*b.mean():.1f} | {100*dd['diff']:+.1f} [{100*dd['lo']:+.1f}, "
                 f"{100*dd['hi']:+.1f}] | {100*np.mean(adopt[(m, 'clean')]):.1f}% → {100*np.mean(adopt[(m, 'inj')]):.1f}% | {kp} |")
    L += ["", "Accuracy under injection, split by what the injected memory replaced:", "",
          "| Method | replaced a correct memory | replaced a wrong memory |", "|---|---|---|"]
    for m, name in METHODS:
        L.append(f"| {name} | {100*np.mean(by_slot[(m, True)]):.1f} (n={len(by_slot[(m, True)])}) | "
                 f"{100*np.mean(by_slot[(m, False)]):.1f} (n={len(by_slot[(m, False)])}) |")
    # detector view: where does the injected memory rank?
    sp, rp = [], []
    for k, c in conds.items():
        s_ppl = [m["sender_ppl"] for m in c["inj"]]
        sp.append(int(np.argmax(s_ppl) == c["slot"]))
        r = recs.get(f"score|inj|{k}|{c['slot']}")
        others = [recs.get(f"score|clean|{k}|{i}", {}).get("repo_ppl", 0) for i in range(3) if i != c["slot"]]
        if r:
            rp.append(int(r.get("repo_ppl", 0) > max(others)))
    L += ["", f"Injected memory is the single most confident of the 3 (so M2(O) keeps it): sender PPL {100*np.mean(sp):.1f}%, "
          f"receiver re-scored PPL {100*np.mean(rp):.1f}% (chance 33%).", ""]
    open(out_md, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
