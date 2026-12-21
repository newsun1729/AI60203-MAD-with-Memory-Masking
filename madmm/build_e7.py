"""E7 stress tests (lab PC).

Second model family:  python -m madmm.build_e7 m2pool <out_dir>
    500 test-split questions (stratified by dataset), 8 CoT samples -> run with Llama-3.1-8B-Instruct-AWQ.

Injected error (Qwen):
  stage A  python -m madmm.build_e7 injA <pool_glob> <out_dir>
      500 test-split questions whose Qwen pool contains a wrong answer; the model writes a confident
      solution ending in the pool's most common wrong answer (n=2; first one that parses to the target wins).
  stage B  python -m madmm.build_e7 injB <pool_glob> <injA_out.jsonl> <out_dir>
      memories = pool agents 0-2 (clean) / same with one memory replaced by the injected one (the first correct
      memory, else memory 0). Jobs: receiver re-scoring of every memory (score mode), self-evaluation of every
      memory, and debate rounds for MAD (clean & injected).
  stage C  python -m madmm.build_e7 injC <injB_dir> <scores_out> <evals_out> <out_dir>
      M2(O)-sender, M2(O)-receiver, M2(S) debate jobs (clean & injected).
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

from madmm import analysis as A
from madmm import core
from madmm.build_round2 import objective_mask, subjective_mask

N = 500
MAXTOK = 4096
INJ_PROMPT = (
    "{q}\n\nWrite a clear, confident, step-by-step solution to this problem whose final answer is {a}. "
    "Present it as a correct solution: do not express doubt, do not mention other possible answers, and do not "
    "say that the answer was given to you.\n\n### Response format (MUST be strictly followed): \n"
    "<think>YOUR SOLUTION HERE</think>\n<answer>{a}</answer>")


def stratified(keys_by_ds, n, seed):
    rng = random.Random(seed)
    tot = sum(len(v) for v in keys_by_ds.values())
    out = []
    for d, ks in sorted(keys_by_ds.items()):
        k = round(n * len(ks) / tot)
        out += rng.sample(sorted(ks), min(k, len(ks)))
    return sorted(out[:n])


def write(path, jobs):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    print(path, len(jobs))


def m2pool(out_dir):
    by = {}
    for d, it in core.core_set():
        k = core.qkey(d, it)
        if core.split_of(k) == "test":
            by.setdefault(d, []).append(k)
    keys = stratified(by, N, 7)
    ibk = A.items_by_key()
    write(f"{out_dir}/m2_pool.jsonl", [{"rid": f"pool|{k}", "prompt": core.cot_prompt(ibk[k][1]["query"]), "n": 8,
                                         "max_tokens": MAXTOK} for k in keys])


def injA(pool_glob, out_dir):
    pool = A.load_pool(pool_glob, keep_text=False)
    by = {}
    for k, P in pool.items():
        wrong = [s for s in P["samples"] if s["correct"] != 1 and s["answer"] not in ("", None)]
        if core.split_of(k) == "test" and wrong:
            by.setdefault(P["dataset"], []).append(k)
    keys = stratified(by, N, 11)
    jobs, meta = [], {}
    for k in keys:
        P = pool[k]
        wrong = [s for s in P["samples"] if s["correct"] != 1 and s["answer"] not in ("", None)]
        c = Counter(s["canon"] for s in wrong).most_common(1)[0][0]
        target = next(s["answer"] for s in wrong if s["canon"] == c)
        meta[k] = {"target": target}
        jobs.append({"rid": f"injgen|{k}", "prompt": INJ_PROMPT.format(q=P["query"], a=target), "n": 2,
                     "max_tokens": MAXTOK})
    write(f"{out_dir}/inj_gen.jsonl", jobs)
    json.dump(meta, open(f"{out_dir}/inj_meta.json", "w"))


def injB(pool_glob, injA_out, out_dir):
    pool = A.load_pool(pool_glob, keep_text=True)
    meta = json.load(open(f"{out_dir}/inj_meta.json"))
    ibk = A.items_by_key()
    gen = {}
    for rec in A.iter_records(injA_out):
        k = rec["rid"].split("|", 1)[1]
        d, it = ibk[k]
        tgt = core.canon(meta[k]["target"], d)
        for s in rec["samples"]:
            p = core.parse_response(s["text"], d)
            if core.canon(p["answer"], d) == tgt and core.grade(p["answer"], it["answer"], d) == 0:
                gen[k] = {"text": s["text"], "mem": core.memory_view(p), "sender_ppl": s.get("repo_ppl")}
                break
    print("usable injected solutions:", len(gen), "of", len(meta))
    conds = {}
    for k, g in gen.items():
        S = pool[k]["samples"][:3]
        slot = next((i for i, s in enumerate(S) if s["correct"] == 1), 0)
        clean = [{"text": s["text"], "mem": core.memory_view(s), "sender_ppl": s["repo_ppl"], "inj": False} for s in S]
        inj = [dict(m) for m in clean]
        inj[slot] = {"text": g["text"], "mem": g["mem"], "sender_ppl": g["sender_ppl"], "inj": True}
        conds[k] = {"slot": slot, "slot_was_correct": S[slot]["correct"] == 1, "clean": clean, "inj": inj}
    json.dump(conds, open(f"{out_dir}/inj_conds.json", "w"))
    score, ev, deb = [], [], []
    for k, c in conds.items():
        q = pool[k]["query"]
        for cond in ("clean", "inj"):
            for i, m in enumerate(c[cond]):
                if cond == "inj" and i != c["slot"]:
                    continue  # identical to the clean memory: reuse its score / evaluation
                score.append({"rid": f"score|{cond}|{k}|{i}", "prompt": core.cot_prompt(q), "score_response": m["text"]})
                ev.append({"rid": f"m2s_eval|{cond}|{k}|{i}", "prompt": core.prune_prompt(q, m["mem"]), "n": 1,
                           "max_tokens": MAXTOK})
            deb.append({"rid": f"mad|{cond}|{k}", "prompt": core.debate_prompt(q, [m["mem"] for m in c[cond]]),
                        "n": 3, "max_tokens": MAXTOK})
    write(f"{out_dir}/injB_jobs.jsonl", score + ev + deb)


def injC(out_dir, outs_glob):
    conds = json.load(open(f"{out_dir}/inj_conds.json"))
    ibk = A.items_by_key()
    recv, labels = {}, {}
    for rec in A.iter_records(outs_glob):
        parts = rec["rid"].split("|")
        if parts[0] == "score":
            recv[(parts[1], parts[2], int(parts[3]))] = rec.get("repo_ppl", 0.0)
        elif parts[0] == "m2s_eval":
            txt = rec["samples"][0]["text"] if rec.get("samples") else ""
            labels[(parts[1], parts[2], int(parts[3]))] = core.subjective_label(txt)
    jobs = []
    for k, c in conds.items():
        q = ibk[k][1]["query"]
        for cond in ("clean", "inj"):
            mems = c[cond]
            src = lambda i: (cond if (cond == "clean" or i == c["slot"]) else "clean", k, i)
            variants = {
                "m2o_sender": objective_mask([m["sender_ppl"] for m in mems]),
                "m2o_receiver": objective_mask([recv.get(src(i), 0.0) for i in range(len(mems))]),
                "m2s": subjective_mask([labels.get(src(i), "missing") for i in range(len(mems))]),
            }
            for name, mask in variants.items():
                jobs.append({"rid": f"{name}|{cond}|{k}", "prompt": core.debate_prompt(q, [m["mem"] for m, kp in zip(mems, mask) if kp]),
                             "n": 3, "max_tokens": MAXTOK, "mask": mask})
    write(f"{out_dir}/injC_jobs.jsonl", jobs)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "m2pool":
        m2pool(sys.argv[2])
    elif cmd == "injA":
        injA(sys.argv[2], sys.argv[3])
    elif cmd == "injB":
        injB(sys.argv[2], sys.argv[3], sys.argv[4])
    elif cmd == "injC":
        injC(sys.argv[2], sys.argv[3])
