# Generic MAD-M2 Kaggle runner. Reads run_config.json from the attached code dataset.
# Each task = one jobs file run data-parallel over all visible GPUs (one vLLM per GPU).
import glob
import json
import os
import shutil
import subprocess
import sys
import time

T0 = time.time()
WORK = "/kaggle/working"
TMP = "/kaggle/tmp"
os.makedirs(TMP, exist_ok=True)
LOG = open(f"{WORK}/runner_log.txt", "a")


def log(*a):
    msg = f"[{(time.time() - T0) / 60:6.1f}m] " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    LOG.write(msg + "\n"); LOG.flush()


CLEAN_ENV = {k: v for k, v in os.environ.items()
             if k not in ("PYTHONPATH", "PYTHONSTARTUP", "PYTHONUSERBASE") and not k.startswith("UV_")}
CLEAN_ENV["PYTHONNOUSERSITE"] = "1"


def sh(cmd, check=True, env=None, capture=False):
    log("$", cmd if len(cmd) < 300 else cmd[:300] + "...")
    r = subprocess.run(cmd, shell=True, env=env or CLEAN_ENV, text=True,
                       stdout=subprocess.PIPE if capture else None, stderr=subprocess.STDOUT if capture else None)
    if check and r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}): {cmd[:200]}\n{(r.stdout or '')[-3000:]}")
    return r


# ---- locate code dataset
marker = glob.glob("/kaggle/input/**/run_config.json", recursive=True)
assert marker, "run_config.json not found under /kaggle/input"
CODE = os.path.dirname(marker[0])
CFG = json.load(open(marker[0]))
log("code dir:", CODE, "| config:", json.dumps({k: v for k, v in CFG.items() if k != "tasks"}))
shutil.copytree(CODE, f"{TMP}/code", dirs_exist_ok=True)
CODE = f"{TMP}/code"
# Llama tail: the lab PC already finished original jobs 1-1664 and works forwards; this kernel works backwards from the end.
_p = f"{CODE}/jobs/llama8_grid_tail.jsonl"; _L = open(_p).readlines()[224:][::-1]; open(_p, "w").writelines(_L)
log("llama tail jobs (reversed, original index >= 1665):", len(_L))
sh("nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv")
NGPU = int(sh("nvidia-smi -L | wc -l", capture=True).stdout.strip())

# ---- resume: copy partial outputs from previous runs that were attached as inputs
for prev in CFG.get("resume_globs", []):
    for p in glob.glob(prev, recursive=True):
        rel = p.split("/out/", 1)[-1] if "/out/" in p else os.path.basename(p)
        dst = f"{WORK}/out/{rel}"
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not os.path.exists(dst):
            shutil.copy(p, dst); log("resumed from", p)

# ---- install vLLM in an isolated venv (try candidates until one generates on this GPU)
sh("pip install -q uv")
VENV = f"{TMP}/venv"
PY = f"{VENV}/bin/python"
MODEL = CFG.get("model", "Qwen/Qwen2.5-7B-Instruct-AWQ")
MODEL_DIR = f"{TMP}/models/" + MODEL.replace("/", "__")


def install(spec):
    if os.path.exists(VENV):
        shutil.rmtree(VENV)
    sh(f"uv venv -q --python-preference only-managed -p 3.12 {VENV}")
    sh(f"uv pip install -q --python {PY} '{spec}' huggingface_hub numpy")
    sh(f"{PY} -c 'import vllm, huggingface_hub; print(vllm.__version__)'")


ok_spec = None
for spec in CFG.get("vllm_candidates", ["vllm"]):
    try:
        install(spec)
        if not os.path.exists(f"{MODEL_DIR}/config.json"):
            sh(f"{PY} -c \"from huggingface_hub import snapshot_download as s; "
               f"s('{MODEL}', local_dir='{MODEL_DIR}')\"")
        r = sh(f"cd {CODE} && {PY} -c \"import vllm,torch;print('vllm',vllm.__version__,'torch',torch.__version__,"
               f"torch.cuda.get_device_capability())\"", capture=True)
        log(r.stdout.strip()[-500:])
        # smoke test: tiny generation through our engine
        smoke = f"{TMP}/smoke.jsonl"
        with open(smoke, "w") as f:
            f.write(json.dumps({"rid": "smoke", "prompt": "What is 2+3? Answer briefly.", "n": 2, "max_tokens": 32}) + "\n")
        if os.path.exists(f"{TMP}/smoke_out.jsonl"):
            os.remove(f"{TMP}/smoke_out.jsonl")
        r = sh(f"cd {CODE} && CUDA_VISIBLE_DEVICES=0 {PY} -m madmm.engine --jobs {smoke} --out {TMP}/smoke_out.jsonl "
               f"--model {MODEL_DIR} --max_model_len 4096 --max_num_seqs 4", check=False, capture=True)
        log(r.stdout[-2500:])
        if r.returncode == 0 and os.path.exists(f"{TMP}/smoke_out.jsonl"):
            rec = json.loads(open(f"{TMP}/smoke_out.jsonl").readline())
            log("smoke ok:", [s["text"][:60] for s in rec["samples"]])
            ok_spec = spec
            break
    except Exception as e:  # noqa
        log("candidate failed:", spec, repr(e)[:1500])
assert ok_spec, "no vLLM candidate worked"
pkgs = sh(f"uv pip freeze --python {PY} | grep -iE '^(vllm|torch|transformers|xformers|triton)=='",
          check=False, capture=True).stdout
log("using", ok_spec, "\n" + pkgs)
json.dump({"vllm_spec": ok_spec, "packages": pkgs}, open(f"{WORK}/env_info.json", "w"))

# ---- tasks
budget_end = T0 + CFG.get("total_budget_h", 11.3) * 3600
for task in CFG["tasks"]:
    name = task["name"]
    out_dir = f"{WORK}/out/{name}"
    os.makedirs(out_dir, exist_ok=True)
    if task.get("pre_cmd"):  # e.g. build jobs from an earlier task's outputs
        sh(f"cd {CODE} && {PY} " + task["pre_cmd"].format(WORK=WORK, CODE=CODE))
    t_model = task.get("model", MODEL)
    t_dir = f"{TMP}/models/" + t_model.replace("/", "__")
    if not os.path.exists(f"{t_dir}/config.json"):
        sh(f"{PY} -c \"from huggingface_hub import snapshot_download as s; s('{t_model}', local_dir='{t_dir}')\"")
    if task.get("cmd"):  # plain command task (e.g. a transformers scoring script), no vLLM engine
        if task.get("setup"):
            sh(task["setup"].format(PY=PY))
        remaining = budget_end - time.time() - 300
        r = sh(f"cd {CODE} && {PY} " + task["cmd"].format(MODEL_DIR=t_dir, OUT=out_dir, BUDGET=f"{max(remaining, 60):.0f}")
               + f" > {out_dir}/log_0.txt 2>&1", check=False)
        log(f"task {name} exit {r.returncode}\n" + open(f"{out_dir}/log_0.txt").read()[-3000:])
        continue
    gpus = task.get("gpus", list(range(NGPU)))
    variants = task.get("variants", [{}])  # e.g. speed test with different max_num_seqs per GPU
    procs = []
    for i, g in enumerate(gpus):
        v = variants[i % len(variants)]
        args = dict(task.get("engine_args", {}))
        args.update(v)
        shard_args = f"--shard {i} --num_shards {len(gpus)}" if not task.get("no_shard") else ""
        out = f"{out_dir}/shard{i}.jsonl" if not task.get("no_shard") else f"{out_dir}/gpu{g}_{i}.jsonl"
        remaining = budget_end - time.time() - 300
        extra = " ".join(f"--{k} {val}" for k, val in args.items())
        cmd = (f"cd {CODE} && CUDA_VISIBLE_DEVICES={g} {PY} -m madmm.engine --jobs {CODE}/{task['jobs']} "
               f"--out {out} --model {t_dir} {shard_args} --time_budget_s {max(remaining, 60):.0f} {extra} "
               f"> {out_dir}/log_{i}.txt 2>&1")
        log("launch", name, "gpu", g, extra)
        procs.append(subprocess.Popen(cmd, shell=True, env=CLEAN_ENV))
        time.sleep(task.get("stagger_s", 20))
    codes = [p.wait() for p in procs]
    for i in range(len(gpus)):
        tail = open(f"{out_dir}/log_{i}.txt").read()[-1500:]
        log(f"task {name} worker {i} exit {codes[i]}\n{tail}")
    if time.time() > budget_end:
        log("total budget exhausted; stopping")
        break
log("ALL DONE")
