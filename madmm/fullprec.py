"""Full-precision check: Qwen2.5-7B-Instruct fp16 vs the AWQ model used everywhere, 100 GSM8K test questions x 8.

python -m madmm.fullprec <fp16.jsonl> <out_md>
"""
import sys

import numpy as np

from madmm import analysis as A
from madmm import core

ROOT = core.ROOT


def main(fp_path, out_md):
    fp = A.load_pool(fp_path, keep_text=False)
    awq = A.load_pool(str(ROOT / "results/main/pool/*.jsonl"), keep_text=False)
    keys = sorted(fp)
    rows = {}
    for name, P in (("AWQ (all experiments)", awq), ("fp16", fp)):
        S = {k: P[k]["samples"] for k in keys}
        rows[name] = {"single": np.array([np.mean([s["correct"] for s in S[k]]) for k in keys]),
                      "sc8": np.array([A.graded_vote(S[k], "gsm8k", P[k]["gold"]) for k in keys], float),
                      "fail": np.mean([s["parse"] == "fail" for k in keys for s in S[k]]),
                      "trunc": np.mean([s["finish"] == "length" for k in keys for s in S[k]]),
                      "tok": np.mean([s["n_out"] for k in keys for s in S[k]])}
    L = ["# Full-precision check (GSM8K, 100 test-split questions × 8 samples, temperature 1.0)", "",
         "| Model | single-sample acc % [95% CI] | SC-8 acc % [95% CI] | parse fail % | truncated % | output tokens |",
         "|---|---|---|---|---|---|"]
    for n, r in rows.items():
        _, lo, hi = A.bootstrap_ci(r["single"]); _, lo2, hi2 = A.bootstrap_ci(r["sc8"])
        L.append(f"| {n} | {100*r['single'].mean():.1f} [{100*lo:.1f}, {100*hi:.1f}] | {100*r['sc8'].mean():.1f} "
                 f"[{100*lo2:.1f}, {100*hi2:.1f}] | {100*r['fail']:.1f} | {100*r['trunc']:.1f} | {r['tok']:.0f} |")
    a, b = rows["fp16"], rows["AWQ (all experiments)"]
    d = a["single"] - b["single"]; rng = np.random.default_rng(0)
    bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    sc = A.paired_diff(a["sc8"], b["sc8"])
    L += ["", f"fp16 − AWQ, single-sample accuracy (paired over questions): {100*d.mean():+.1f} pp "
          f"[{100*np.percentile(bs, 2.5):+.1f}, {100*np.percentile(bs, 97.5):+.1f}]; SC-8: {100*sc['diff']:+.1f} pp "
          f"[{100*sc['lo']:+.1f}, {100*sc['hi']:+.1f}], McNemar p = {sc['mcnemar_p']:.3g}."]
    open(out_md, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(*sys.argv[1:3])
