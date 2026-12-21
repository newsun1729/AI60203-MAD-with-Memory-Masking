"""E2: reproduction of Table 1 (paper protocol) + audit on the full core set.

python -m madmm.report_e2 <results_dir>
expects <results_dir>/pool/*.jsonl and optionally <results_dir>/{mad,m2o,m2s}/*.jsonl
writes <results_dir>/e2_tables.md and e2_per_question.json
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from madmm import analysis as A
from madmm import core

PAPER = {  # Qwen2.5-7B-Instruct rows of Table 1
    "CoT": {"aime24": 3.3, "aime25": 3.3, "mmlu_pro": (36.0, 6.3), "math": (49.2, 3.8), "gsm8k": (64.8, 5.4)},
    "CoT-SC": {"aime24": 10.0, "aime25": 10.0, "mmlu_pro": (39.2, 4.0), "math": (58.0, 1.0), "gsm8k": (83.6, 3.9)},
    "MAD": {"aime24": 13.3, "aime25": 6.7, "mmlu_pro": (43.0, 2.2), "math": (55.6, 3.7), "gsm8k": (91.8, 2.4)},
    "MAD-M2(S)": {"aime24": 13.3, "aime25": 3.3, "mmlu_pro": (43.6, 2.3), "math": (56.8, 2.1), "gsm8k": (89.0, 4.0)},
    "MAD-M2(O)": {"aime24": 6.7, "aime25": 6.7, "mmlu_pro": (42.4, 5.3), "math": (54.2, 2.6), "gsm8k": (89.0, 2.0)},
}
DS_ORDER = ["aime24", "aime25", "mmlu_pro", "math", "gsm8k"]


def load_round2(pattern, ibk):
    """rid 'mad|gsm8k:3' -> list of parsed second-round agents."""
    out = {}
    for rec in A.iter_records(pattern):
        name, key = rec["rid"].split("|", 1)
        d, it = ibk[key]
        ags = []
        for s in rec.get("samples", []):
            p = core.parse_response(s["text"], d)
            ags.append({"answer": p["answer"], "parse": p["parse"], "finish": s["finish"], "n_out": s["n_out"],
                        "n_in": rec["n_in"], "correct": core.grade(p["answer"], it["answer"], d),
                        "canon": core.canon(p["answer"], d)})
        out[key] = ags
    return out


def load_evals(pattern):
    toks = defaultdict(int)
    for rec in A.iter_records(pattern):
        key = rec["rid"].split("|")[1]
        for s in rec.get("samples", []):
            toks[key] += rec["n_in"] + s["n_out"]
    return toks


def main(rdir):
    rdir = Path(rdir)
    ibk = A.items_by_key()
    pool = A.load_pool(str(rdir / "pool" / "*.jsonl"), keep_text=False)
    r2 = {}
    for m in ["mad", "m2o", "m2s"]:
        if list((rdir / m).glob("*.jsonl")):
            r2[m] = load_round2(str(rdir / m / "*.jsonl"), ibk)
    ev_tok = load_evals(str(rdir / "m2s_eval" / "*.jsonl")) if (rdir / "m2s_eval").exists() else {}

    # ---------------- per-question outcomes and token costs
    per_q = {}
    for key, P in pool.items():
        d, gold, S = P["dataset"], P["gold"], P["samples"]
        tok1 = [s["n_in"] + s["n_out"] for s in S]
        row = {"dataset": d, "split": core.split_of(key)}
        row["CoT"] = (S[0]["correct"], tok1[0])
        row["CoT-SC"] = (A.graded_vote(S[:6], d, gold), sum(tok1[:6]))
        row["SC-8"] = (A.graded_vote(S[:8], d, gold), sum(tok1[:8]))
        row["CW-vote(6)"] = (A.weighted_vote(S[:6], d, gold, "mean_conf"), sum(tok1[:6]))
        row["Select-lowPPL(3)"] = (A.select_best(S[:3], d, gold, "repo_ppl"), sum(tok1[:3]))
        row["Vote-R1(3)"] = (A.graded_vote(S[:3], d, gold), sum(tok1[:3]))
        for m, label in [("mad", "MAD"), ("m2o", "MAD-M2(O)"), ("m2s", "MAD-M2(S)")]:
            if m in r2 and key in r2[m] and r2[m][key]:
                ags = r2[m][key]
                acc = A.graded_vote(ags, d, gold)
                tok = sum(tok1[:3]) + sum(a["n_in"] + a["n_out"] for a in ags) + (ev_tok.get(key, 0) if m == "m2s" else 0)
                row[label] = (acc, tok)
                row[label + "_flips"] = {
                    "r1_majority": A.graded_vote(S[:3], d, gold), "r2_majority": acc,
                    "n_correct_r1": int(sum(s["correct"] for s in S[:3])), "n_correct_r2": int(sum(a["correct"] for a in ags)),
                    "parse_fail_r2": sum(a["parse"] == "fail" for a in ags), "trunc_r2": sum(a["finish"] == "length" for a in ags)}
        row["parse_fail_r1"] = sum(s["parse"] == "fail" for s in S)
        row["trunc_r1"] = sum(s["finish"] == "length" for s in S)
        per_q[key] = row
    methods = [m for m in ["CoT", "CoT-SC", "MAD", "MAD-M2(S)", "MAD-M2(O)", "Vote-R1(3)", "Select-lowPPL(3)",
                           "CW-vote(6)", "SC-8"] if any(m in r for r in per_q.values())]

    lines = []
    # ---------------- Table A: paper protocol (5 seeds x 100, AIME full)
    lines.append("## A. Paper protocol (seeds 41-45, 100 questions each; AIME all 30) — accuracy %, mean ± std over seeds\n")
    lines.append("| Method | " + " | ".join(DS_ORDER) + " |")
    lines.append("|---|" + "---|" * len(DS_ORDER))
    for m in [m for m in methods if m in PAPER]:
        cells = []
        for d in DS_ORDER:
            if d.startswith("aime"):
                ks = [core.qkey(d, it) for it in core.load_dataset(d)]
                v = [per_q[k][m][0] for k in ks if k in per_q and m in per_q[k]]
                ours = f"{100 * np.mean(v):.1f}" if v else "–"
            else:
                accs = []
                for s in core.PAPER_SEEDS:
                    ks = [core.qkey(d, it) for it in core.paper_subset(d, s)]
                    v = [per_q[k][m][0] for k in ks if k in per_q and m in per_q[k]]
                    if len(v) == len(ks):
                        accs.append(100 * np.mean(v))
                ours = f"{np.mean(accs):.1f} ± {np.std(accs):.1f}" if accs else "–"
            p = PAPER.get(m, {}).get(d)
            ps = (f"{p[0]} ± {p[1]}" if isinstance(p, tuple) else f"{p}") if p is not None else "–"
            cells.append(f"{ours} (paper {ps})")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")

    # ---------------- Table B: full core set with 95% bootstrap CI + tokens
    lines.append("\n## B. Full core set — accuracy % [95% bootstrap CI], mean input+output tokens per question\n")
    dsets = DS_ORDER + ["pooled"]
    lines.append("| Method | " + " | ".join(dsets) + " | tokens/q |")
    lines.append("|---|" + "---|" * (len(dsets) + 1))
    for m in methods:
        cells = []
        for d in dsets:
            v = [r[m][0] for r in per_q.values() if m in r and (d == "pooled" or r["dataset"] == d)]
            if v:
                mu, lo, hi = A.bootstrap_ci(v)
                cells.append(f"{100 * mu:.1f} [{100 * lo:.1f}, {100 * hi:.1f}] (n={len(v)})")
            else:
                cells.append("–")
        tok = [r[m][1] for r in per_q.values() if m in r]
        lines.append(f"| {m} | " + " | ".join(cells) + f" | {np.mean(tok):.0f} |")

    # ---------------- paired comparisons on the pooled set
    lines.append("\n## C. Paired differences on questions where both methods ran (pooled)\n")
    lines.append("| A vs B | diff (pp) [95% CI] | A-only right | B-only right | McNemar p | Holm p |")
    lines.append("|---|---|---|---|---|---|")
    pairs = [("MAD-M2(S)", "MAD"), ("MAD-M2(O)", "MAD"), ("MAD-M2(S)", "CoT-SC"), ("MAD-M2(O)", "CoT-SC"),
             ("MAD", "CoT-SC"), ("Select-lowPPL(3)", "MAD-M2(O)"), ("CW-vote(6)", "CoT-SC")]
    res = {}
    for a, b in pairs:
        ks = [k for k, r in per_q.items() if a in r and b in r]
        if ks:
            res[(a, b)] = A.paired_diff([per_q[k][a][0] for k in ks], [per_q[k][b][0] for k in ks])
    hp = A.holm({k: v["mcnemar_p"] for k, v in res.items() if k in pairs[:4]})
    for (a, b), r in res.items():
        lines.append(f"| {a} vs {b} | {100 * r['diff']:+.1f} [{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}] | {r['a_only']} | "
                     f"{r['b_only']} | {r['mcnemar_p']:.3g} | {hp.get((a, b), float('nan')):.3g} |")

    # ---------------- parse failures, truncation, flips
    lines.append("\n## D. Parse failures and truncations (answers)\n")
    lines.append("| Dataset | R1 answers | R1 parse fail | R1 truncated | " +
                 " | ".join(f"{m} parse fail / trunc" for m in ["MAD", "MAD-M2(S)", "MAD-M2(O)"]) + " |")
    lines.append("|---|---|---|---|---|---|---|")
    for d in DS_ORDER:
        rs = [r for r in per_q.values() if r["dataset"] == d]
        n = 8 * len(rs)
        cells = [f"{sum(r['parse_fail_r1'] for r in rs)} ({100 * sum(r['parse_fail_r1'] for r in rs) / max(n, 1):.1f}%)",
                 f"{sum(r['trunc_r1'] for r in rs)}"]
        for m in ["MAD", "MAD-M2(S)", "MAD-M2(O)"]:
            fl = [r[m + "_flips"] for r in rs if m + "_flips" in r]
            cells.append(f"{sum(f['parse_fail_r2'] for f in fl)} / {sum(f['trunc_r2'] for f in fl)}" if fl else "–")
        lines.append(f"| {d} | {n} | " + " | ".join(cells) + " |")

    lines.append("\n## E. Flips between rounds (question level, majority of 3; answer level, # correct of 3)\n")
    lines.append("| Method | Q right→wrong | Q wrong→right | answers lost | answers gained |")
    lines.append("|---|---|---|---|---|")
    for m in ["MAD", "MAD-M2(S)", "MAD-M2(O)"]:
        fl = [r[m + "_flips"] for r in per_q.values() if m + "_flips" in r]
        if not fl:
            continue
        cw = sum(f["r1_majority"] == 1 and f["r2_majority"] == 0 for f in fl)
        wc = sum(f["r1_majority"] == 0 and f["r2_majority"] == 1 for f in fl)
        delta = [f["n_correct_r2"] - f["n_correct_r1"] for f in fl]
        lines.append(f"| {m} | {cw} | {wc} | {-sum(x for x in delta if x < 0)} | {sum(x for x in delta if x > 0)} |")

    # pool composition (feeds E3/E4)
    comp = Counter()
    for k, P in pool.items():
        c = sum(s["correct"] for s in P["samples"][:3])
        comp[(P["dataset"], int(c))] += 1
    lines.append("\n## F. First-round composition (# correct of 3 agents)\n")
    lines.append("| Dataset | 0/3 | 1/3 | 2/3 | 3/3 |")
    lines.append("|---|---|---|---|---|")
    for d in DS_ORDER:
        lines.append(f"| {d} | " + " | ".join(str(comp[(d, c)]) for c in range(4)) + " |")

    out = "\n".join(lines)
    (rdir / "e2_tables.md").write_text(out)
    json.dump(per_q, open(rdir / "e2_per_question.json", "w"))
    print(out)


if __name__ == "__main__":
    main(sys.argv[1])
