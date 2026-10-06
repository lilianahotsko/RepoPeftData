"""Tool Experiment B: serve-time token overhead, C2L vs. RAG (real pipeline).

Quantifies the zero-token-overhead claim on the real benchmark using the
actual RAG chunk cache and retrieval code:
  * C2L prompt  = the file prefix only (repo knowledge is in the adapter
                  weights) -> 0 extra tokens.
  * RAG prompt  = retrieved top-k chunks prepended to the prefix (repo
                  knowledge as tokens) -> +chunk tokens per request.

Reports mean prompt tokens, mean per-request token overhead (k=3,5), the
overhead ratio, and (on a subset) the GPU prefill latency / time-to-first-token
difference caused by those extra tokens. Accuracy is NOT measured here (it is
reported in the main paper); this is a pure serving-cost measurement.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluation.data_utils import load_split, get_bos_id
from baselines.rag.test_rag import (
    load_cached_index, embed_query, retrieve_chunks, format_rag_prompt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits-dir", default=os.path.join(os.environ.get("SCRATCH", ""), "REPO_DATASET"))
    ap.add_argument("--cache-dir", default=os.path.join(os.environ.get("SCRATCH", ""), "RAG_CHUNK_CACHE"))
    ap.add_argument("--split", default="cr_test")
    ap.add_argument("--model-name", default="Qwen/Qwen2.5-Coder-1.5B")
    ap.add_argument("--embed-model-name", default="Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--top-ks", default="3,5")
    ap.add_argument("--n", type=int, default=2000,
                    help="examples to sample for token counts (0 = skip; counts are "
                         "device-independent so they need only be measured once)")
    ap.add_argument("--latency-n", type=int, default=60, help="examples for prefill timing")
    ap.add_argument("--max-input-tokens", type=int, default=16384)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=0,
                    help="torch intra-op threads (CPU runs; 0 = leave default)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    use_cuda = args.device.startswith("cuda") and torch.cuda.is_available()
    if args.threads:
        torch.set_num_threads(args.threads)
    # bf16 is the right serving dtype on an H100; on CPU the realistic
    # PyTorch path is fp32, so pick per device rather than hardcoding.
    dtype = torch.bfloat16 if use_cuda else torch.float32

    def _sync():
        if use_cuda:
            torch.cuda.synchronize()

    print(f"device={args.device} cuda={use_cuda} dtype={dtype} "
          f"threads={torch.get_num_threads()}")

    top_ks = [int(x) for x in args.top_ks.split(",")]
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

    splits_dir = Path(args.splits_dir)
    cache_dir = Path(args.cache_dir)
    items = load_split(splits_dir, args.split)
    if not items:
        raise SystemExit(f"no items for {args.split} in {splits_dir}")
    random.seed(0)
    random.shuffle(items)
    # keep the same seeded shuffle as the GPU run so the latency subset is the
    # identical set of examples even when token counting is skipped.
    sample = items[:args.n] if args.n > 0 else items[:args.latency_n]
    print(f"loaded {len(items)} items; using {len(sample)} "
          f"({'token counts + latency' if args.n > 0 else 'latency only'})")

    tok = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bos_id = get_bos_id(tok)

    embed_tok = AutoTokenizer.from_pretrained(args.embed_model_name, use_fast=True)
    embed_model = AutoModel.from_pretrained(args.embed_model_name, torch_dtype=dtype)
    embed_model.to(args.device).eval()

    # cache indices per repo, loaded lazily
    repo_index = {}

    def get_index(repo):
        if repo not in repo_index:
            repo_index[repo] = load_cached_index(cache_dir, repo)
        return repo_index[repo]

    c2l_toks = []
    rag_toks = {k: [] for k in top_ks}
    overhead = {k: [] for k in top_ks}
    n_retr = {k: [] for k in top_ks}

    for i, it in enumerate(sample if args.n > 0 else []):
        prefix, repo = it["prefix"], it["repo"]
        c2l_n = len(tok.encode(prefix, add_special_tokens=False)) + 1  # +BOS
        c2l_toks.append(c2l_n)
        idx = get_index(repo)
        qemb = embed_query(prefix[-2000:], embed_model, embed_tok, args.device).cpu()
        for k in top_ks:
            chunks = retrieve_chunks(qemb, idx, top_k=k)
            rp = format_rag_prompt(prefix, chunks, prompt_format="plain", repo=repo)
            rn = len(tok.encode(rp, add_special_tokens=False)) + 1
            rn = min(rn, args.max_input_tokens)
            rag_toks[k].append(rn)
            overhead[k].append(max(0, rn - c2l_n))
            n_retr[k].append(len(chunks))
        if (i + 1) % 200 == 0:
            print(f"  token count {i+1}/{len(sample)}", flush=True)

    def stats(xs):
        a = np.array(xs, dtype=float)
        return {"mean": round(float(a.mean()), 1), "median": round(float(np.median(a)), 1),
                "p90": round(float(np.percentile(a, 90)), 1)}

    summary = {
        "split": args.split, "device": args.device,
        "threads": torch.get_num_threads(), "dtype": str(dtype),
        "n_token_examples": len(c2l_toks), "rag": {}}
    if c2l_toks:
        summary["c2l_prompt_tokens"] = stats(c2l_toks)
        summary["c2l_repo_overhead_tokens"] = 0
    for k in (top_ks if c2l_toks else []):
        summary["rag"][f"top{k}"] = {
            "prompt_tokens": stats(rag_toks[k]),
            "repo_overhead_tokens": stats(overhead[k]),
            "mean_chunks_retrieved": round(float(np.mean(n_retr[k])), 2),
            "overhead_ratio_vs_c2l": round(np.mean(rag_toks[k]) / max(np.mean(c2l_toks), 1), 2),
        }

    # ---------- prefill latency (time-to-first-token) ----------
    print(f"measuring prefill latency on {args.device}...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, trust_remote_code=True, torch_dtype=dtype,
        device_map={"": args.device})
    model.eval()

    def ttft(input_ids):
        ids = torch.tensor([input_ids[-args.max_input_tokens:]], device=args.device)
        _sync(); t0 = time.time()
        with torch.no_grad():
            model.generate(ids, max_new_tokens=1, do_sample=False,
                           pad_token_id=tok.pad_token_id)
        _sync()
        return time.time() - t0

    # warm up kernels across a range of sequence lengths so the timed
    # measurements are not polluted by first-call compilation / allocation.
    # A full CPU sweep at 3k tokens costs minutes, so keep it short there.
    for L in ((128, 512, 1024, 2048, 3072) if use_cuda else (64, 256)):
        _ = ttft([bos_id] + [tok.eos_token_id] * L)
    _sync()

    lat_c2l, lat_rag = [], {k: [] for k in top_ks}
    lat_sample = sample[:args.latency_n]

    def _write_latency(final: bool):
        """Persist results as we go: a CPU sweep can outlive its time limit,
        and partial latency measurements are still usable."""
        if not lat_c2l:
            return
        block = {"n": len(lat_c2l), "complete": final,
                 "c2l": {"mean": round(float(np.mean(lat_c2l)), 4),
                         "median": round(float(np.median(lat_c2l)), 4)}}
        for k in top_ks:
            if lat_rag[k]:
                block[f"rag_top{k}"] = {
                    "mean": round(float(np.mean(lat_rag[k])), 4),
                    "median": round(float(np.median(lat_rag[k])), 4),
                    "slowdown_vs_c2l": round(np.mean(lat_rag[k]) / max(np.mean(lat_c2l), 1e-6), 2),
                    "added_latency_s": round(float(np.mean(lat_rag[k]) - np.mean(lat_c2l)), 4),
                }
        summary["prefill_latency_s"] = block
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(summary, indent=2))

    for j, it in enumerate(lat_sample):
        prefix, repo = it["prefix"], it["repo"]
        c2l_ids = [bos_id] + tok.encode(prefix, add_special_tokens=False)
        lat_c2l.append(ttft(c2l_ids))
        idx = get_index(repo)
        qemb = embed_query(prefix[-2000:], embed_model, embed_tok, args.device).cpu()
        for k in top_ks:
            chunks = retrieve_chunks(qemb, idx, top_k=k)
            rp = format_rag_prompt(prefix, chunks, prompt_format="plain", repo=repo)
            rag_ids = [bos_id] + tok.encode(rp, add_special_tokens=False)
            lat_rag[k].append(ttft(rag_ids))
        every = 20 if use_cuda else 2
        if (j + 1) % every == 0:
            _write_latency(final=False)
            print(f"  latency {j+1}/{len(lat_sample)}  "
                  f"c2l={np.mean(lat_c2l):.3f}s "
                  + " ".join(f"rag{k}={np.mean(lat_rag[k]):.3f}s" for k in top_ks),
                  flush=True)

    _write_latency(final=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
