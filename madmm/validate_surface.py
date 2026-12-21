"""Check the fitted E3 surface against measured MAD / M2(O) / M2(S) on the test split (python -m madmm.validate_surface)."""
import json, numpy as np
from collections import defaultdict
from scipy.special import expit, logit
from madmm.build_round2 import objective_mask
rows=json.load(open("results/e5/signals.json")); th=json.load(open("results/e5/e5_summary.json"))["theta"]
per=json.load(open("results/main/e2_per_question.json"))
def f(c,e,p):
    if c==0 and e==0: return p
    return float(expit(th[3]+th[4]*logit(p)+th[0]*c-th[1]*e+th[2]*c*e))
maj=lambda x:x**3+3*x**2*(1-x)
byq=defaultdict(list)
for r in rows:
    if r["split"]=="test": byq[r["key"]].append(r)
pred=defaultdict(list); meas=defaultdict(list); grp=defaultdict(lambda: defaultdict(list))
for k,R in byq.items():
    R=sorted(R,key=lambda r:r["i"]); p=(sum(r["y"] for r in R)+.5)/9; A=R[:3]
    masks={"MAD":[1,1,1],"MAD-M2(O)":objective_mask([a["repo_ppl"] for a in A]),
           "MAD-M2(S)":[a["verbal"]!=0.0 for a in A],"oracle":[a["y"]==1 for a in A]}
    c0=int(sum(a["y"] for a in A))
    for m,mk in masks.items():
        c=sum(1 for a,x in zip(A,mk) if x and a["y"]==1); e=sum(1 for a,x in zip(A,mk) if x and a["y"]!=1)
        pr=maj(f(c,e,p)); pred[m].append(pr); grp[m][c0].append(pr)
        if m in per[k]: meas[m].append(per[k][m][0]); grp[m+"_meas"][c0].append(per[k][m][0])
for m in pred:
    print(f"{m:10s} predicted {100*np.mean(pred[m]):.1f}  measured {100*np.mean(meas[m]) if meas[m] else float('nan'):.1f}")
    print("   by #correct in R1 (pred/meas):", {c:(round(100*np.mean(grp[m][c]),1), round(100*np.mean(grp[m+'_meas'][c]),1) if grp[m+'_meas'][c] else None) for c in range(4)})
print("--- agent level (mean #correct of 3 in round 2 / 3)")
for m in ("MAD","MAD-M2(O)","MAD-M2(S)"):
    P=defaultdict(list); M=defaultdict(list)
    for k,R in byq.items():
        R=sorted(R,key=lambda r:r["i"]); p=(sum(r["y"] for r in R)+.5)/9; A=R[:3]
        mk={"MAD":[1,1,1],"MAD-M2(O)":objective_mask([a["repo_ppl"] for a in A]),"MAD-M2(S)":[a["verbal"]!=0.0 for a in A]}[m]
        c=sum(1 for a,x in zip(A,mk) if x and a["y"]==1); e=sum(1 for a,x in zip(A,mk) if x and a["y"]!=1)
        c0=int(sum(a["y"] for a in A))
        fl=per[k].get(m+"_flips")
        if fl: P[c0].append(f(c,e,p)); M[c0].append(fl["n_correct_r2"]/3); P["all"].append(f(c,e,p)); M["all"].append(fl["n_correct_r2"]/3)
    print(m, {g:(round(100*np.mean(P[g]),1), round(100*np.mean(M[g]),1), len(P[g])) for g in [0,1,2,3,"all"]})
