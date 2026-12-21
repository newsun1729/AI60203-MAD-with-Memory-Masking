"""Execute model-written program-of-thought checks in a sandbox (macOS sandbox-exec: no network, no file writes
outside a scratch dir; CPU limit; wall-clock timeout). Output: {key: [last stdout line or None, ...]}.

python -m madmm.run_programs <program_out_glob> <scratch_dir> <out.json>
"""
import json
import os
import re
import resource
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

from madmm.analysis import iter_records

PROFILE = """(version 1)
(allow default)
(deny network*)
(deny file-write*)
(allow file-write* (subpath "{tmp}") (literal "/dev/null") (literal "/dev/stdout") (literal "/dev/stderr"))
"""


def extract(text):
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL)
    return m[-1] if m else None


def limits():
    resource.setrlimit(resource.RLIMIT_CPU, (8, 8))


def run_one(code, tmp):
    if not code:
        return None
    d = tempfile.mkdtemp(dir=tmp)
    p = os.path.join(d, "prog.py")
    open(p, "w").write(code)
    prof = PROFILE.format(tmp=os.path.realpath(d))
    try:
        r = subprocess.run(["sandbox-exec", "-p", prof, sys.executable, "-I", "-S", p], cwd=d, capture_output=True,
                           text=True, timeout=10, preexec_fn=limits, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return None
    if r.returncode != 0:
        return None
    lines = [l.strip() for l in r.stdout.strip().splitlines() if l.strip()]
    return lines[-1][:200] if lines else None


def main(glob_, tmp, out):
    os.makedirs(tmp, exist_ok=True)
    tasks = []
    for rec in iter_records(glob_):
        k = rec["rid"].split("|", 1)[1]
        for i, s in enumerate(rec["samples"]):
            tasks.append((k, i, extract(s["text"])))
    res = {}
    with ThreadPoolExecutor(8) as ex:
        for (k, i, _), o in zip(tasks, ex.map(lambda t: run_one(t[2], tmp), tasks)):
            res.setdefault(k, [None] * 3)[i] = o
    json.dump(res, open(out, "w"))
    ok = sum(o is not None for v in res.values() for o in v)
    print(f"{len(res)} questions, {ok}/{len(tasks)} programs produced output")


if __name__ == "__main__":
    main(*sys.argv[1:4])
