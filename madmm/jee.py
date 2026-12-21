"""JEEBench (Arora et al., EMNLP 2023) in the MAD-M2 prompt format.

Question text = official per-type prefix + "Problem: <question>" (dair-iitd/jeebench inference.py), then the
same CoT / debate wrapper and XML answer format the MAD-M2 repo uses, so all methods run unchanged.
Scoring follows compute_metrics.py (accuracy with partial credit) and the paper's exam scheme.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from madmm import core

JEE_PATH = core.ROOT / "data" / "jeebench" / "data" / "dataset.json"
PREFIX = {
    "MCQ": "In this problem, only one option will be correct. Give a detailed solution and end the solution with the final answer.",
    "MCQ(multiple)": "In this problem, multiple options can be correct. Give a detailed solution and end the solution with the final answer.",
    "Integer": "In this problem, the final answer will be a non-negative integer. Give a detailed solution and end the solution with the final answer.",
    "Numeric": "In this problem, the final will be a numeric value. Give the numerical answer correct upto the 2nd decimal digit. Give a detailed solution and end the solution with the final answer.",
}
FORMAT_HINT = {
    "MCQ": "Put only the option letter (A, B, C or D) inside <answer></answer>.",
    "MCQ(multiple)": "Put only the correct option letters (e.g. ACD) inside <answer></answer>.",
    "Integer": "Put only the final non-negative integer inside <answer></answer>.",
    "Numeric": "Put only the final numeric value inside <answer></answer>.",
}


@lru_cache(maxsize=1)
def load() -> list[dict]:
    data = json.load(open(JEE_PATH))
    for d in data:
        d["id"] = f"{d['description'].replace(' ', '_')}#{d['index']}"
        d["year"] = int(re.search(r"20\d\d", d["description"]).group(0))
        q = d["question"].replace("\n\n", "\n").strip()
        d["query"] = f"{PREFIX[d['type']]} {FORMAT_HINT[d['type']]}\n\nProblem: {q}"
    return data


def by_key():
    return {f"jee:{d['id']}": d for d in load()}


def split(d) -> str:
    """JEEBench authors tuned thresholds on 2016-2021 and tested on 2022-2023."""
    return "cal" if d["year"] <= 2021 else "test"


def _answer_text(text: str) -> str:
    m = re.findall(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if m:
        return m[-1].strip()
    b = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text)
    if b:
        return b[-1].strip()
    tail = text.strip().splitlines()[-1] if text.strip() else ""
    return tail[-60:]


def parse(text: str, qtype: str) -> str:
    """Canonical answer string; 'None' if nothing usable (= abstain in exam scoring)."""
    a = _answer_text(text)
    if qtype in ("MCQ", "MCQ(multiple)"):
        a2 = re.sub(r"\\(?:text|mathrm|textbf)\{([^}]*)\}", r"\1", a).upper()
        a2 = re.sub(r"\b(OPTIONS?|AND|ANSWER|IS|ARE|CORRECT|THE)\b", " ", a2)
        if re.fullmatch(r"[\sA-D\(\)\[\],;:&\.\$\\{}]*", a2):  # e.g. "ABD", "(A),(C)", "A, B and D"
            letters = re.findall(r"[A-D]", a2)
        else:
            letters = re.findall(r"\(?\b([A-D])\b\)?", a2)
        if not letters:
            return "None"
        s = sorted(set(letters))
        return s[0] if qtype == "MCQ" and len(s) == 1 else ("".join(s) if qtype == "MCQ(multiple)" else "".join(s))
    nums = re.findall(r"-?\d+(?:\.\d+)?(?:[eE]-?\d+)?", a.replace(",", ""))
    if not nums:
        return "None"
    try:
        v = float(nums[0] if len(nums) == 1 else nums[-1])
    except ValueError:
        return "None"
    return str(int(round(v))) if qtype == "Integer" and abs(v - round(v)) < 1e-6 else f"{v:.2f}".rstrip("0").rstrip(".")


def accuracy_score(gold: str, resp: str, qtype: str) -> float:
    """compute_metrics.compute_score (partial credit for MCQ(multiple))."""
    if qtype == "MCQ(multiple)":
        g = {c for c in "ABCD" if c in gold}; r = {c for c in "ABCD" if c in resp}
        if r == g:
            return 1.0
        return 0.25 * len(r) if not (r - g) else 0.0
    if qtype == "MCQ":
        return float({c for c in "ABCD" if c in gold} == {c for c in "ABCD" if c in resp})
    if resp == "None":
        return 0.0
    try:
        return float(abs(float(gold) - float(resp)) <= 0.01)
    except ValueError:
        return 0.0


def exam_marks(gold: str, resp: str, qtype: str) -> float:
    """JEE-Advanced scheme used by the JEEBench exam setting. 'None' = skipped = 0."""
    if resp == "None":
        return 0.0
    if qtype == "MCQ":
        return 3.0 if accuracy_score(gold, resp, qtype) == 1.0 else -1.0
    if qtype == "MCQ(multiple)":
        g = {c for c in "ABCD" if c in gold}; r = {c for c in "ABCD" if c in resp}
        if r == g:
            return 4.0
        if r - g:
            return -2.0
        return float(len(r))
    return 3.0 if accuracy_score(gold, resp, qtype) == 1.0 else 0.0


def is_correct(gold, resp, qtype) -> float:
    """Strict correctness (exact set match) used for masks, votes and detectors."""
    return float(accuracy_score(gold, resp, qtype) == 1.0)


def memory_view(text: str, qtype: str) -> dict:
    m = re.search(r"<think>(.*?)</think>", text, re.DOTALL)
    return {"think": (m.group(1).strip() if m else text), "answer": parse(text, qtype)}


def pool_jobs(n=8, max_tokens=4096):
    return [{"rid": f"pool|{k}", "prompt": core.cot_prompt(d["query"]), "n": n, "max_tokens": max_tokens}
            for k, d in by_key().items()]


if __name__ == "__main__":
    out = core.ROOT / "kaggle" / "code_ds" / "jobs" / "jee_pool.jsonl"
    with open(out, "w") as f:
        for j in pool_jobs():
            f.write(json.dumps(j) + "\n")
    print(out, len(load()))


def round2_stage1(pool_path, out_dir, n_agents=3, max_tokens=4096):
    """MAD / M2(O) / M2(S)-eval jobs for JEEBench, same rules as madmm.build_round2."""
    from madmm.build_round2 import objective_mask
    K = by_key(); mad, m2o, ev, mems = [], [], [], []
    for line in open(pool_path):
        rec = json.loads(line); key = rec["rid"].split("|", 1)[1]; d = K[key]
        S = rec["samples"][:n_agents]
        ms = [memory_view(s["text"], d["type"]) for s in S]
        mad.append({"rid": f"mad|{key}", "prompt": core.debate_prompt(d["query"], ms), "n": n_agents, "max_tokens": max_tokens})
        mask = objective_mask([s["repo_ppl"] for s in S])
        m2o.append({"rid": f"m2o|{key}", "prompt": core.debate_prompt(d["query"], [m for m, k in zip(ms, mask) if k]),
                    "n": n_agents, "max_tokens": max_tokens, "mask": mask})
        for i, m in enumerate(ms):
            ev.append({"rid": f"m2s_eval|{key}|{i}", "prompt": core.prune_prompt(d["query"], m), "n": 1, "max_tokens": max_tokens})
        mems.append({"key": key, "query": d["query"], "mems": ms})
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for name, js in [("jee_e2_stage1", mad + m2o + ev), ("jee_mems", mems)]:
        with open(f"{out_dir}/{name}.jsonl", "w") as f:
            for j in js:
                f.write(json.dumps(j) + "\n")
    print(len(mad), len(m2o), len(ev))
