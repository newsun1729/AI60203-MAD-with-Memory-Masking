"""Core, GPU-free pieces of the MAD-M2 reproduction harness.

Everything here mirrors the official repo (tmlr-group/MAD-MM) code paths exactly:
  * prompts            -> src/reasoning_models.py::prompts_with_format + src/prompts.py
  * answer extraction  -> src/models.py::_answer_process (extract_answers, then \\boxed fallback)
  * voting             -> src/utils.py::if_reach_consensus with dataset_2_process_fn
  * grading            -> src/evaluator.py::<Dataset>Eval.calculate_score
  * 100-question seeds -> src/evaluator.py::BaseEvaluator.load_data (np.random.choice)
"""
from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from madmm.ref_src import evaluator as ref_eval
from madmm.ref_src.prompts import COT_PROMPT, DEBATE_PROMPT, PRUNE_PROMPT
from madmm.ref_src.utils import (
    dataset_2_process_fn,
    extract_answers,
    extract_answers_with_box,
    extract_with_label,
    if_reach_consensus,
    normalize_answer,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("MADMM_DATA", ROOT / "ref_MAD-MM" / "processed_data"))

DATASETS = ["gsm8k", "math", "mmlu_pro", "aime24", "aime25"]
# Extra letter-answer multiple-choice sets (not in the paper), parsed and graded exactly like MMLU-Pro.
ALIAS = {"csqa": "mmlu_pro"}
EXTRA_DATA = {"csqa": ROOT / "data" / "csqa" / "csqa_test.jsonl"}  # CommonsenseQA dev split (Talmor et al., 2019)


def _ds(dataset: str) -> str:
    return ALIAS.get(dataset, dataset)
PAPER_SEEDS = [41, 42, 43, 44, 45]
FORMAT_SUFFIX = (
    "\n\n### Response format (MUST be strictly followed) (DO NOT include any other formats "
    "except for the given XML format): \n<think>YOUR THINKING HERE</think>\n"
    "<answer>YOUR FINAL ANSWER ONLY, NO OTHER TEXT</answer>."
)


# --------------------------------------------------------------------------- data
@lru_cache(maxsize=None)
def load_dataset(name: str) -> list[dict]:
    with open(EXTRA_DATA.get(name, DATA_DIR / name / f"{name}_test.jsonl")) as f:
        return [json.loads(line) for line in f]


def paper_subset(name: str, seed: int) -> list[dict]:
    """Exactly the subset BaseEvaluator.load_data draws for this seed."""
    data = load_dataset(name)
    if name in ("aime24", "aime25"):
        return list(data)
    np.random.seed(seed)
    return list(np.random.choice(data, size=100, replace=False))


def qkey(name: str, item: dict) -> str:
    return f"{name}:{item['id']}"


def core_set(mmlu_target: int = 1000, topup_seed: int = 2026) -> list[tuple[str, dict]]:
    """Core question set from Plan.md: full GSM8K, union of paper seeds for MATH,
    union of paper seeds topped up to `mmlu_target` for MMLU-Pro, all of AIME 24/25."""
    out: list[tuple[str, dict]] = []
    out += [("gsm8k", it) for it in load_dataset("gsm8k")]
    for name in ("math", "mmlu_pro"):
        seen, items = set(), []
        for s in PAPER_SEEDS:
            for it in paper_subset(name, s):
                if it["id"] not in seen:
                    seen.add(it["id"]); items.append(it)
        if name == "mmlu_pro" and len(items) < mmlu_target:
            rest = [it for it in load_dataset(name) if it["id"] not in seen]
            rng = np.random.RandomState(topup_seed)
            idx = rng.choice(len(rest), size=mmlu_target - len(items), replace=False)
            items += [rest[i] for i in sorted(idx)]
        out += [(name, it) for it in items]
    for name in ("aime24", "aime25"):
        out += [(name, it) for it in load_dataset(name)]
    return out


def split_of(key: str, cal_frac: float = 0.2) -> str:
    """Deterministic hash split: 'cal' (20%) or 'test' (80%)."""
    h = int(hashlib.sha256(f"madmm-split-v1|{key}".encode()).hexdigest()[:8], 16)
    return "cal" if (h % 10_000) < cal_frac * 10_000 else "test"


# --------------------------------------------------------------------------- prompts
def cot_prompt(question: str) -> str:
    return f"{question}\n{COT_PROMPT}" + FORMAT_SUFFIX


def debate_prompt(question: str, memories: list[dict]) -> str:
    """`memories` are parsed responses {'think':..., 'answer':...}, rendered with str()
    exactly like the repo. Empty memory list falls back to the CoT prompt (repo behaviour)."""
    if not memories:
        return cot_prompt(question)
    ctx = "\n".join(str(m) for m in memories)
    return DEBATE_PROMPT.format(question=question, context=ctx) + FORMAT_SUFFIX


def prune_prompt(question: str, memory: dict) -> str:
    return PRUNE_PROMPT.format(question=question, solution=memory)


# --------------------------------------------------------------------------- parsing
def parse_response(text: str, dataset: str) -> dict:
    """Repo's LanguageModel._answer_process. Returns {'think','answer'} and a parse flag."""
    try:
        r = extract_answers(text=text, dataset_name=_ds(dataset))
        return {"think": r["think"], "answer": r["answer"], "parse": "primary"}
    except ValueError:
        try:
            return {"think": text, "answer": extract_answers_with_box(text), "parse": "boxed"}
        except Exception:
            return {"think": text, "answer": "", "parse": "fail"}


def memory_view(parsed: dict) -> dict:
    """What the repo puts into the debate context (only these two keys)."""
    return {"think": parsed["think"], "answer": parsed["answer"]}


def subjective_label(text: str) -> str:
    """'yes' / 'no' / other (NOT SURE or unparseable) — repo's _subjective_prune."""
    lab = extract_with_label(text, "label")
    return normalize_answer(lab)


def vote(answers: list[str], dataset: str):
    """Repo's if_reach_consensus(answers, dataset_2_process_fn(dataset))."""
    return if_reach_consensus(list(answers), dataset_2_process_fn(_ds(dataset)))


# --------------------------------------------------------------------------- grading
_EVAL_CLS = {
    "gsm8k": ref_eval.GSM8KEval,
    "math": ref_eval.MATHEval,
    "mmlu_pro": ref_eval.MMLUProEval,
    "aime24": ref_eval.AIMEEval,
    "aime25": ref_eval.AIMEEval,
}
_EVALUATORS = {k: object.__new__(v) for k, v in _EVAL_CLS.items()}


def grade(pred, ground_truth, dataset: str) -> float:
    """Repo's calculate_score. None (exception inside grader) counts as 0, as np.mean of
    a list containing None would have crashed in the repo; we record it as wrong."""
    if pred is None:
        return 0.0
    try:
        s = _EVALUATORS[_ds(dataset)].calculate_score(str(pred) if dataset != "gsm8k" else pred, ground_truth)
    except Exception:
        return 0.0
    return float(s) if s is not None else 0.0


def gold_answer(item: dict, dataset: str) -> str:
    return item["answer"]


@lru_cache(maxsize=200_000)
def _canon(ans: str, dataset: str):
    f = dataset_2_process_fn(_ds(dataset))
    try:
        return f(ans)
    except Exception:
        return ans


def canon(ans: str, dataset: str):
    return _canon(ans if ans is not None else "", dataset)
