"""Build jobs files for the Kaggle / lab-PC engine.

python -m madmm.build_jobs pool       -> jobs/pool.jsonl      (E1: 8 CoT samples per core question)
python -m madmm.build_jobs speedtest  -> jobs/speedtest.jsonl (E0: 24 mixed questions x 8 samples)
"""
import json
import sys
from pathlib import Path

from madmm import core

OUT = core.ROOT / "kaggle" / "code_ds" / "jobs"


def write(name, jobs):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{name}.jsonl", "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    print(name, len(jobs), "requests,", sum(j.get("n", 1) for j in jobs), "sequences")


def pool_jobs(n=8, max_tokens=4096):
    return [{"rid": f"pool|{core.qkey(d, it)}", "prompt": core.cot_prompt(it["query"]), "n": n,
             "max_tokens": max_tokens} for d, it in core.core_set()]


def speedtest_jobs():
    cs = core.core_set()
    pick = {"gsm8k": 10, "math": 7, "mmlu_pro": 7}
    jobs = []
    for d, k in pick.items():
        items = [it for dd, it in cs if dd == d][:k]
        jobs += [{"rid": f"speed|{core.qkey(d, it)}", "prompt": core.cot_prompt(it["query"]), "n": 8,
                  "max_tokens": 4096} for it in items]
    return jobs


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "pool":
        write("pool", pool_jobs())
    elif what == "speedtest":
        write("speedtest", speedtest_jobs())
