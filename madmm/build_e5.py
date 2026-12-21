"""E5 detector jobs that need the GPU.

python -m madmm.build_e5 ptrue <pool_glob> <out>     P(True): one forward pass per pool answer, first-token top-20
python -m madmm.build_e5 program <out>               program-of-thought: 3 short Python programs per maths question

P(True) prompt follows Kadavath et al. / CISC: the model sees the question and a full proposed solution and is
asked whether it is correct; P(True) = p(Yes) / (p(Yes) + p(No)) from the first generated token.
"""
import json
import sys

from madmm import analysis as A
from madmm import core

PTRUE = ("Question: {q}\n\nProposed solution:\n{sol}\n\nProposed final answer: {ans}\n\n"
         "Is the proposed final answer correct? Reply with exactly one word: Yes or No.")
PROGRAM = ("Write a short Python 3 program that computes the final answer to the following problem. "
           "Use only the standard library (math, fractions, itertools, sympy is NOT available). "
           "The program must print only the final answer as a number or simplified expression on the last line.\n\n"
           "Problem: {q}\n\nReturn only the code in a single ```python block.")


def ptrue_jobs(pool_glob):
    pool = A.load_pool(pool_glob, keep_text=True)
    jobs = []
    for k in sorted(pool):
        P = pool[k]
        for i, s in enumerate(P["samples"]):
            sol = s["think"] if len(s["think"]) < 12000 else s["think"][-12000:]
            jobs.append({"rid": f"ptrue|{k}|{i}", "prompt": PTRUE.format(q=P["query"], sol=sol, ans=s["answer"]),
                         "n": 1, "max_tokens": 1, "temperature": 0.0, "first_token_topk": 20})
    return jobs


def program_jobs():
    return [{"rid": f"prog|{core.qkey(d, it)}", "prompt": PROGRAM.format(q=it["query"]), "n": 3, "max_tokens": 1024,
             "temperature": 0.7, "logprobs": False}
            for d, it in core.core_set() if d in ("gsm8k", "math", "aime24", "aime25")]


if __name__ == "__main__":
    kind = sys.argv[1]
    jobs = ptrue_jobs(sys.argv[2]) if kind == "ptrue" else program_jobs()
    out = sys.argv[3] if kind == "ptrue" else sys.argv[2]
    with open(out, "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    print(out, len(jobs))
