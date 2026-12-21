"""E2 job builders: second debate round for MAD, MAD-M2(O) and MAD-M2(S), from the cached pool.

Round-1 agents = pool samples 0..2 (3 agents, as in the paper). All 3 round-2 agents receive the same
(masked) context, exactly like the repo, so each question is one request with n=3.

python -m madmm.build_round2 stage1 <pool_glob> <out_dir>   -> mad.jsonl, m2o.jsonl, m2s_eval.jsonl
python -m madmm.build_round2 stage2 <pool_glob> <eval_glob> <out_dir> -> m2s.jsonl
"""
import glob
import json
import sys
from pathlib import Path

from madmm import core

N_AGENTS = 3
MAX_TOK = 4096


def read_pool(pattern):
    ibk = {core.qkey(d, it): (d, it) for d, it in core.core_set()}
    out = {}
    for p in sorted(glob.glob(pattern)):
        for line in open(p):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = rec["rid"].split("|", 1)[1]
            d, it = ibk[key]
            agents = []
            for s in rec["samples"][:N_AGENTS]:
                agents.append({"mem": core.memory_view(core.parse_response(s["text"], d)),
                               "repo_ppl": s.get("repo_ppl", 0.0)})
            out[key] = (d, it, agents)
    return out


def objective_mask(ppls):
    """Repo's _objective_prune: threshold = sorted(desc)[n//2]; keep ppl > threshold."""
    thr = sorted(ppls, reverse=True)[len(ppls) // 2]
    return [p > thr for p in ppls]


def subjective_mask(labels, strict=False):
    return [l == "yes" or (l != "no" and not strict) for l in labels]


def write(path, jobs):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    print(path, len(jobs))


def stage1(pool_glob, out_dir):
    pool = read_pool(pool_glob)
    mad, m2o, ev = [], [], []
    for key, (d, it, agents) in pool.items():
        mems = [a["mem"] for a in agents]
        mad.append({"rid": f"mad|{key}", "prompt": core.debate_prompt(it["query"], mems), "n": N_AGENTS,
                    "max_tokens": MAX_TOK})
        mask = objective_mask([a["repo_ppl"] for a in agents])
        kept = [m for m, k in zip(mems, mask) if k]
        m2o.append({"rid": f"m2o|{key}", "prompt": core.debate_prompt(it["query"], kept), "n": N_AGENTS,
                    "max_tokens": MAX_TOK, "mask": mask})
        for i, m in enumerate(mems):
            ev.append({"rid": f"m2s_eval|{key}|{i}", "prompt": core.prune_prompt(it["query"], m), "n": 1,
                       "max_tokens": MAX_TOK})
    write(f"{out_dir}/mad.jsonl", mad)
    write(f"{out_dir}/m2o.jsonl", m2o)
    write(f"{out_dir}/m2s_eval.jsonl", ev)


def stage2(pool_glob, eval_glob, out_dir, strict=False):
    pool = read_pool(pool_glob)
    labels = {}
    for p in sorted(glob.glob(eval_glob)):
        for line in open(p):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            _, key, i = rec["rid"].split("|")
            txt = rec["samples"][0]["text"] if rec.get("samples") else ""
            labels[(key, int(i))] = core.subjective_label(txt)
    jobs = []
    for key, (d, it, agents) in pool.items():
        labs = [labels.get((key, i), "missing") for i in range(len(agents))]
        mask = subjective_mask(labs, strict)
        kept = [a["mem"] for a, k in zip(agents, mask) if k]
        name = "m2s_strict" if strict else "m2s"
        jobs.append({"rid": f"{name}|{key}", "prompt": core.debate_prompt(it["query"], kept), "n": N_AGENTS,
                     "max_tokens": MAX_TOK, "mask": mask, "labels": labs})
    write(f"{out_dir}/{'m2s_strict' if strict else 'm2s'}.jsonl", jobs)


if __name__ == "__main__" and sys.argv[1] in ("stage1", "stage2"):
    if sys.argv[1] == "stage1":
        stage1(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "stage2":
        stage2(sys.argv[2], sys.argv[3], sys.argv[4], strict=len(sys.argv) > 5 and sys.argv[5] == "strict")


def dump_mems(pool_glob, out):
    pool = read_pool(pool_glob)
    with open(out, "w") as f:
        for key, (d, it, agents) in pool.items():
            f.write(json.dumps({"key": key, "query": it["query"], "mems": [a["mem"] for a in agents]}) + "\n")


def stage2_from_mems(mems_file, eval_glob, out_path, strict=False):
    labels = {}
    for p in sorted(glob.glob(eval_glob)):
        for line in open(p):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not rec["rid"].startswith("m2s_eval|"):
                continue
            _, key, i = rec["rid"].split("|")
            txt = rec["samples"][0]["text"] if rec.get("samples") else ""
            labels[(key, int(i))] = core.subjective_label(txt)
    jobs = []
    for line in open(mems_file):
        r = json.loads(line)
        labs = [labels.get((r["key"], i), "missing") for i in range(len(r["mems"]))]
        mask = subjective_mask(labs, strict)
        kept = [m for m, k in zip(r["mems"], mask) if k]
        jobs.append({"rid": f"m2s|{r['key']}", "prompt": core.debate_prompt(r["query"], kept), "n": N_AGENTS,
                     "max_tokens": MAX_TOK, "mask": mask, "labels": labs})
    write(out_path, jobs)


if __name__ == "__main__" and sys.argv[1] in ("dump_mems", "stage2m"):
    if sys.argv[1] == "dump_mems":
        dump_mems(sys.argv[2], sys.argv[3])
    else:
        stage2_from_mems(sys.argv[2], sys.argv[3], sys.argv[4])
