"""Debate (MAD) minus the vote of 8 (SC-8), per dataset, for the full Qwen-7B run and the Llama-8B run.

Paired bootstrap 95% CI over questions. Official (strict) grading, as in the main tables.
python -m madmm.debate_vs_vote  -> results/main/debate_vs_vote.json and .md
"""
import json

import numpy as np

from madmm import core

ROOT = core.ROOT
RUNS = [("Qwen-7B, full sets", "qwen7_full", ROOT / "results/main/e2_per_question.json"),
        ("Llama-8B, test split", "llama8", ROOT / "results/llama/e2_per_question.json")]
DATASETS = [None, "gsm8k", "math", "mmlu_pro", "aime"]


def paired_boot(a, b, rng, n=10000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    i = rng.integers(0, len(a), (n, len(a)))
    d = (a[i] - b[i]).mean(1)
    return 100 * (a - b).mean(), 100 * np.percentile(d, 2.5), 100 * np.percentile(d, 97.5)


def main():
    rng = np.random.default_rng(0)
    out, L = {}, ["# Debate minus vote of 8, per dataset (official grading)", "",
                  "| Run | Dataset | n | MAD | SC-8 | MAD − SC-8 [95% CI] |", "|---|---|---|---|---|---|"]
    for label, tag, path in RUNS:
        d = json.load(open(path)); keys = sorted(d)
        for ds in DATASETS:
            ks = [k for k in keys if ds is None or k.startswith(ds)]
            a = [d[k]["MAD"][0] for k in ks]; b = [d[k]["SC-8"][0] for k in ks]
            diff, lo, hi = paired_boot(a, b, rng)
            out[f"{tag}|{ds or 'all'}"] = {"n": len(ks), "mad": 100 * np.mean(a), "sc8": 100 * np.mean(b), "diff": diff, "ci": [lo, hi]}
            L.append(f"| {label} | {ds or 'all'} | {len(ks)} | {100*np.mean(a):.1f} | {100*np.mean(b):.1f} | {diff:+.1f} [{lo:+.1f}, {hi:+.1f}] |")
    json.dump(out, open(ROOT / "results/main/debate_vs_vote.json", "w"), indent=1)
    open(ROOT / "results/main/debate_vs_vote.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
