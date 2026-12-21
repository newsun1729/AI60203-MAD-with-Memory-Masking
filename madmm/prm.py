"""Maths verifier signal: Qwen2.5-Math-PRM-7B step rewards for pool answers 0-2 on the maths sets.

python -m madmm.prm build <out_jobs.jsonl>                       (local) one job per answer: query + steps
python -m madmm.prm run <jobs.jsonl> <model_dir> <out.jsonl>     (GPU) step rewards, resumable

Steps = the reasoning split on blank lines (as on the model card), plus a final "\\boxed{answer}" step.
Per answer we keep every step's P(correct); summaries (min, last, product) are computed at analysis time.
"""
import json
import os
import re
import sys
import time

SYSTEM = "Please reason step by step, and put your final answer within \\boxed{}."
SEP = "<extra_0>"
MAX_STEPS = 40


def steps_of(think, answer):
    t = re.sub(r"</?think>", "", think or "").strip()
    st = [s.strip() for s in re.split(r"\n\s*\n", t) if s.strip()]
    if len(st) > MAX_STEPS:  # merge the tail so the step count stays bounded
        st = st[: MAX_STEPS - 1] + ["\n".join(st[MAX_STEPS - 1:])]
    st.append(f"The final answer is \\boxed{{{answer}}}.")
    return st


def build(out):
    from madmm import analysis as A
    pool = A.load_pool(str(A.core.ROOT / "results/main/pool/*.jsonl"), keep_text=True)
    n = 0
    with open(out, "w") as f:
        for k, P in sorted(pool.items()):
            if P["dataset"] == "mmlu_pro":
                continue
            for i, s in enumerate(P["samples"][:3]):
                f.write(json.dumps({"rid": f"prm|{k}|{i}", "query": P["query"], "steps": steps_of(s["think"], s["answer"])}) + "\n")
                n += 1
    print(out, n, "answers")


def load_model(model_dir):
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    try:
        model = AutoModel.from_pretrained(model_dir, device_map="auto", torch_dtype=torch.float16, trust_remote_code=True).eval()

        def fwd(ids, att):
            return model(input_ids=ids, attention_mask=att)[0]
        print("loaded with remote code", flush=True)
        return tok, fwd
    except Exception as e:  # fallback: Qwen2 backbone + the PRM's 2-layer score head, loaded by hand
        print("remote code failed, manual load:", repr(e)[:500], flush=True)
    import glob
    from safetensors.torch import load_file
    from transformers import Qwen2Model
    base = Qwen2Model.from_pretrained(model_dir, device_map="auto", torch_dtype=torch.float16).eval()
    sd = {}
    for p in glob.glob(f"{model_dir}/*.safetensors"):
        sd.update({k: v for k, v in load_file(p).items() if k.startswith("score.")})
    h = base.config.hidden_size
    head = torch.nn.Sequential(torch.nn.Linear(h, h), torch.nn.ReLU(), torch.nn.Linear(h, 2))
    head.load_state_dict({k[len("score."):]: v for k, v in sd.items()})
    dev = base.norm.weight.device
    head = head.to(dev, torch.float16).eval()

    def fwd(ids, att):
        return head(base(input_ids=ids, attention_mask=att).last_hidden_state.to(dev))
    return tok, fwd


def run(jobs_p, model_dir, out, budget_s=1e12, max_len=4096, batch_tokens=6000):
    import torch
    t0 = time.time()
    done = set()
    if os.path.exists(out):
        for line in open(out):
            try:
                done.add(json.loads(line)["rid"])
            except json.JSONDecodeError:
                pass
    jobs = [j for j in map(json.loads, open(jobs_p)) if j["rid"] not in done]
    tok, fwd = load_model(model_dir)
    sep_id = tok.encode(SEP)[0]
    enc = []
    for j in jobs:
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": j["query"]},
                {"role": "assistant", "content": SEP.join(j["steps"]) + SEP}]
        ids = tok.encode(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False))
        if len(ids) > max_len:  # keep the final steps (the answer) and the question; drop the middle
            ids = ids[:max_len // 2] + ids[-max_len // 2:]
        enc.append((j["rid"], ids))
    enc.sort(key=lambda x: len(x[1]))
    print(f"{len(enc)} to score, {len(done)} already done", flush=True)
    i = 0; n = 0
    with open(out, "a") as f, torch.no_grad():
        while i < len(enc):
            if time.time() - t0 > budget_s:
                print("time budget reached", flush=True); break
            L = len(enc[i][1]); b = max(1, batch_tokens // max(L, 1))
            chunk = enc[i:i + b]; i += len(chunk)
            Lm = max(len(x[1]) for x in chunk)
            ids = torch.full((len(chunk), Lm), tok.pad_token_id or 0, dtype=torch.long)
            att = torch.zeros((len(chunk), Lm), dtype=torch.long)
            for r, (_, x) in enumerate(chunk):
                ids[r, :len(x)] = torch.tensor(x); att[r, :len(x)] = 1
            dev = "cuda:0"
            logits = fwd(ids.to(dev), att.to(dev)).float()
            probs = torch.softmax(logits, -1)[..., 1].cpu()
            for r, (rid, x) in enumerate(chunk):
                pos = [p for p, t in enumerate(x) if t == sep_id]
                f.write(json.dumps({"rid": rid, "step_p": [round(float(probs[r, p]), 5) for p in pos]}) + "\n")
            n += len(chunk)
            if n % 200 < len(chunk):
                f.flush(); print(f"{n}/{len(enc)} in {(time.time()-t0)/60:.1f} min", flush=True)
    print("done", n, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2])
    else:
        run(sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5]) if len(sys.argv) > 5 else 1e12)
