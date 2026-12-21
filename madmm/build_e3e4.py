"""E3 response-surface grid and E4 oracle masking jobs, built from the graded pool (CPU).

python -m madmm.build_e3e4 <pool_glob> <out_dir>
  e3_grid.jsonl : contested set (>=3 right & >=3 wrong of 8), cells c+e<=3 minus (0,0), n=2 each
                  wide set (>=1 right & >=1 wrong, not contested), cells (1,0),(0,1),(1,1), n=2 each
  e4_oracle.jsonl : mixed first rounds (agents 0-2 have >=1 right and >=1 wrong): keep only right memories, n=3
  e3_meta.json  : which pool samples went into each cell, and whether the wrong memories agree
"""
import json
import random
import sys
from pathlib import Path

from madmm import analysis as A
from madmm import core

CONTESTED_CELLS = [(1, 0), (2, 0), (3, 0), (0, 1), (0, 2), (0, 3), (1, 1), (2, 1), (1, 2)]
WIDE_CELLS = [(1, 0), (0, 1), (1, 1)]
N_CONTESTED, N_WIDE, N_PER_CELL = 200, 400, 2
MAX_TOK = 4096


def main(pool_glob, out_dir):
    rng = random.Random(20261116)
    pool = A.load_pool(pool_glob, keep_text=True)
    keys = sorted(pool)
    contested, wide, mixed3 = [], [], []
    for k in keys:
        S = pool[k]["samples"]
        nc = sum(s["correct"] == 1 for s in S)
        nw = len(S) - nc
        if nc >= 3 and nw >= 3:
            contested.append(k)
        elif nc >= 1 and nw >= 1:
            wide.append(k)
        c3 = sum(s["correct"] == 1 for s in S[:3])
        if 0 < c3 < 3:
            mixed3.append(k)
    print(f"contested {len(contested)}, wide {len(wide)}, mixed first rounds {len(mixed3)}")
    rng.shuffle(contested); rng.shuffle(wide)
    contested = sorted(contested[:N_CONTESTED]); wide = sorted(wide[:N_WIDE])

    jobs, meta = [], {}
    for setname, ks, cells in [("contested", contested, CONTESTED_CELLS), ("wide", wide, WIDE_CELLS)]:
        for k in ks:
            P = pool[k]; S = P["samples"]
            right = [i for i, s in enumerate(S) if s["correct"] == 1]
            wrong = [i for i, s in enumerate(S) if s["correct"] != 1]
            for (c, e) in cells:
                ri = rng.sample(right, c); wi = rng.sample(wrong, e)
                order = ri + wi; rng.shuffle(order)
                mems = [core.memory_view(S[i]) for i in order]
                rid = f"e3|{setname}|{c}|{e}|{k}"
                jobs.append({"rid": rid, "prompt": core.debate_prompt(P["query"], mems), "n": N_PER_CELL,
                             "max_tokens": MAX_TOK})
                wrong_canons = {S[i]["canon"] for i in wi}
                meta[rid] = {"set": setname, "c": c, "e": e, "key": k, "mem_idx": order,
                             "wrong_agree": (len(wi) >= 2 and len(wrong_canons) == 1),
                             "pool_acc": sum(s["correct"] for s in S) / len(S)}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with open(f"{out_dir}/e3_grid.jsonl", "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    json.dump(meta, open(f"{out_dir}/e3_meta.json", "w"))
    print("e3 jobs", len(jobs), "sequences", sum(j["n"] for j in jobs))

    orc = []
    for k in mixed3:
        P = pool[k]; S = P["samples"][:3]
        kept = [core.memory_view(s) for s in S if s["correct"] == 1]
        orc.append({"rid": f"oracle|{k}", "prompt": core.debate_prompt(P["query"], kept), "n": 3, "max_tokens": MAX_TOK})
    with open(f"{out_dir}/e4_oracle.jsonl", "w") as f:
        for j in orc:
            f.write(json.dumps(j) + "\n")
    print("e4 jobs", len(orc))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
