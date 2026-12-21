"""Resumable offline vLLM generation worker.

Input : jobs JSONL, one object per request:
        {"rid": str, "prompt": str (user message), "n": int, "max_tokens": int?, "temperature": float?,
         "logprobs": bool?}
Output: results JSONL, one object per request (all n samples together), appended and flushed
        after every chunk, so a killed session can resume where it stopped.

Each sample stores text, token counts, finish reason, and compact float16 arrays (base64) of
  lp   : log-prob of the sampled token
  top1 : log-prob of the rank-1 token (what the official repo's "perplexity" actually uses)
  topk : mean log-prob over the top-k candidates (DeepConf token confidence = -topk)
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import sys
import time
import zlib

import numpy as np


def b64(arr) -> str:
    return base64.b64encode(np.asarray(arr, dtype=np.float16).tobytes()).decode()


def unb64(s: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), dtype=np.float16).astype(np.float32)


def done_rids(path: str) -> set:
    out = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    out.add(json.loads(line)["rid"])
                except Exception:
                    pass  # truncated last line from a killed session
    return out


def summarize_logprobs(sample, k: int):
    lp, top1, topk = [], [], []
    if sample.logprobs is None:
        return None
    for tok_id, d in zip(sample.token_ids, sample.logprobs):
        if d is None:
            continue
        chosen = d.get(tok_id)
        lp.append(chosen.logprob if chosen is not None else float("nan"))
        vals = sorted((v for v in d.values()), key=lambda v: (v.rank if v.rank is not None else 1e9))
        r1 = next((v.logprob for v in vals if v.rank == 1), max(v.logprob for v in vals))
        top1.append(r1)
        cands = [v.logprob for v in vals if v.rank is not None and v.rank <= k] or [v.logprob for v in vals]
        cands = [c if c > -1e4 else -1e4 for c in cands]
        topk.append(sum(cands) / len(cands))
    return lp, top1, topk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--max_num_seqs", type=int, default=32)
    ap.add_argument("--max_model_len", type=int, default=20480)
    ap.add_argument("--gpu_mem", type=float, default=0.90)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--quantization", default=None)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=128, help="requests per flush")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--default_max_tokens", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--time_budget_s", type=float, default=1e12, help="stop cleanly after this")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--enforce_eager", action="store_true")
    ap.add_argument("--max_num_batched_tokens", type=int, default=0)
    ap.add_argument("--kv_cache_dtype", default="auto")
    ap.add_argument("--attention_backend", default=None)
    ap.add_argument("--cpu_offload_gb", type=float, default=0)
    args = ap.parse_args()

    t_start = time.time()
    jobs = []
    with open(args.jobs) as f:
        for i, line in enumerate(f):
            if i % args.num_shards == args.shard:
                jobs.append(json.loads(line))
    done = done_rids(args.out)
    todo = [j for j in jobs if j["rid"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"[shard {args.shard}] {len(jobs)} jobs, {len(done)} done, {len(todo)} to do", flush=True)
    if not todo:
        return

    from vllm import LLM, SamplingParams

    kw = dict(model=args.model, dtype=args.dtype, max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_mem, max_num_seqs=args.max_num_seqs,
              tensor_parallel_size=args.tp, seed=args.seed, enable_prefix_caching=True)
    if args.max_num_batched_tokens:
        kw["max_num_batched_tokens"] = args.max_num_batched_tokens
    if args.attention_backend:
        kw["attention_backend"] = args.attention_backend
    if args.kv_cache_dtype != "auto":
        kw["kv_cache_dtype"] = args.kv_cache_dtype
    if args.enforce_eager:
        kw["enforce_eager"] = True
    if args.cpu_offload_gb:
        kw["cpu_offload_gb"] = args.cpu_offload_gb
    if args.quantization:
        kw["quantization"] = args.quantization
    llm = LLM(**kw)
    tok = llm.get_tokenizer()
    max_prompt = args.max_model_len - 64

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tot_out = tot_in = 0
    gen_t0 = time.time()
    for c0 in range(0, len(todo), args.chunk):
        if time.time() - t_start > args.time_budget_s:
            print(f"[shard {args.shard}] time budget reached, stopping cleanly", flush=True)
            break
        chunk = todo[c0 : c0 + args.chunk]
        prompts, params, keep = [], [], []
        for j in chunk:
            text = tok.apply_chat_template([{"role": "user", "content": j["prompt"]}],
                                           tokenize=False, add_generation_prompt=True)
            n_in = len(tok(text, add_special_tokens=False).input_ids)
            if j.get("score_response") is not None:  # teacher-forced scoring of a given response
                full = text + j["score_response"]
                n_full = len(tok(full, add_special_tokens=False).input_ids)
                if n_full + 2 > args.max_model_len:
                    keep.append((j, None, n_in)); continue
                prompts.append(full)
                params.append(SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=1))
                keep.append((j, len(prompts) - 1, n_in))
                continue
            want = j.get("max_tokens", args.default_max_tokens)
            mt = min(want, args.max_model_len - n_in - 8)
            if mt < min(16, want):
                keep.append((j, None, n_in))
                continue
            prompts.append(text)
            params.append(SamplingParams(
                n=j.get("n", 1), temperature=j.get("temperature", 1.0), top_p=1.0, max_tokens=mt,
                logprobs=(j.get("first_token_topk") or args.topk) if j.get("logprobs", True) else None,
                seed=(zlib.crc32(j["rid"].encode()) & 0x7FFFFFFF) if j.get("seeded") else None))
            keep.append((j, len(prompts) - 1, n_in))
        outs = llm.generate(prompts, params, use_tqdm=False) if prompts else []
        with open(args.out, "a") as f:
            for j, idx, n_in in keep:
                rec = {"rid": j["rid"], "n_in": n_in, "samples": []}
                if idx is None:
                    rec["error"] = "prompt_too_long"
                else:
                    o = outs[idx]
                    if j.get("score_response") is not None:
                        lp, top1 = [], []
                        for pos in range(n_in, len(o.prompt_token_ids)):
                            dct = o.prompt_logprobs[pos] or {}
                            tid = o.prompt_token_ids[pos]
                            lp.append(dct[tid].logprob if tid in dct else float("nan"))
                            r1 = [v.logprob for v in dct.values() if v.rank == 1]
                            top1.append(r1[0] if r1 else (lp[-1]))
                        vl = [x for x in top1 if not math.isnan(x) and not math.isinf(x)]
                        rec.update({"n_resp": len(lp), "repo_ppl": math.exp(sum(vl) / len(vl)) if vl else 0.0,
                                    "mean_lp": float(np.nanmean(lp)) if lp else float("nan")})
                        f.write(json.dumps(rec) + "\n")
                        continue
                    rec["n_in"] = len(o.prompt_token_ids)
                    for s in o.outputs:
                        smp = {"text": s.text, "n_out": len(s.token_ids), "finish": s.finish_reason}
                        st = summarize_logprobs(s, args.topk) if j.get("logprobs", True) else None
                        if st:
                            lp, top1, topk = st
                            smp["lp"], smp["top1"], smp["topk"] = b64(lp), b64(top1), b64(topk)
                            vl = [x for x in top1 if x is not None and not math.isinf(x)]
                            smp["repo_ppl"] = math.exp(sum(vl) / len(vl)) if vl else float("inf")
                            smp["mean_lp"] = float(np.nanmean(lp)) if lp else float("nan")
                        if j.get("first_token_topk") and s.logprobs:
                            smp["ft"] = [[v.decoded_token, v.logprob] for v in
                                         sorted(s.logprobs[0].values(), key=lambda v: v.logprob, reverse=True)]
                        rec["samples"].append(smp)
                        tot_out += smp["n_out"]
                    tot_in += rec["n_in"]
                f.write(json.dumps(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())
        el = time.time() - gen_t0
        print(f"[shard {args.shard}] {min(c0 + args.chunk, len(todo))}/{len(todo)} req | out {tot_out} tok "
              f"| {tot_out / el:.1f} out-tok/s | in {tot_in} | {el / 60:.1f} min", flush=True)


if __name__ == "__main__":
    sys.exit(main())
