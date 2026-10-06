"""Tool Experiment D: assertion-completion exact match for the CPU GGUF backend.

Table 2 of the demo paper reports exact match for the GPU bitsandbytes
backends only (hf / 8bit / 4bit); the llama.cpp Q4_K_M path is omitted on the
grounds that its decoder differs. This script supplies the missing row so the
CPU backend is held to the same standard.

Comparability is the whole point, so the prompt construction (BOS + raw
prefix, left-truncated), the decoding (greedy, 64 new tokens) and the scoring
(``postprocess_prediction`` then ``exact_match``) are taken from the existing
benchmark code rather than reimplemented.

Two phases:

  --prep   for each repository: generate the LoRA with the hypernetwork at the
           split-boundary endpoint, export it as a PEFT adapter, and convert it
           to a GGUF LoRA. Cached on disk, so this is done once (GPU is fine).
  (score)  for each held-out assertion: run llama.cpp with the base Q4_K_M and
           that repository's GGUF LoRA, and score the completion. Shardable
           with --shard/--num-shards for a job array.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluation.data_utils import load_split
from evaluation.metrics import exact_match, postprocess_prediction


class RepoTimeout(Exception):
    pass


@contextmanager
def time_limit(seconds: int):
    if seconds <= 0:
        yield
        return

    def _handler(signum, frame):
        raise RepoTimeout(f"exceeded {seconds}s")

    old = signal.signal(signal.SIGALRM, _handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def group_by_repo(seq, key):
    out = OrderedDict()
    for x in seq:
        out.setdefault(key(x), []).append(x)
    return out


def llama_bin(lcpp: Path) -> str:
    for name in ("llama-completion", "llama-cli"):
        p = lcpp / "build" / "bin" / name
        if p.exists():
            return str(p)
    raise SystemExit(f"no llama binary under {lcpp}/build/bin")


_NOISE = (re.compile(r"^\[ Prompt:.*\]$", re.M), re.compile(r"^\s*Exiting\.\.\.\s*$", re.M))


def gguf_complete(prompt: str, base_gguf: str, lora_gguf: str | None,
                  lcpp: Path, threads: int, n_tokens: int) -> str:
    """Greedy completion via llama.cpp, returning only the generated text.

    ``--no-display-prompt`` keeps the echoed prompt out of stdout and
    ``-r "\\n"`` stops at the first newline, which is where
    ``postprocess_prediction`` would truncate anyway.
    """
    cmd = [llama_bin(lcpp), "-m", base_gguf, "-p", prompt,
           "-n", str(n_tokens), "-t", str(threads), "--temp", "0",
           "--no-display-prompt", "-r", "\n"]
    if lora_gguf:
        cmd += ["--lora", lora_gguf]
    for extra in (["-no-cnv", "-st"], ["-st"], ["-no-cnv"], []):
        res = subprocess.run(cmd + extra, capture_output=True, text=True)
        if res.returncode == 0:
            out = res.stdout
            for pat in _NOISE:
                out = pat.sub("", out)
            return out.strip()
    raise RuntimeError(f"llama.cpp failed:\n{res.stderr[-1500:]}")


class HFScorer:
    """fp16 transformers + PEFT reference, scored on the same items as GGUF.

    The published benchmark evaluates a different item set (44.7k QnAs) from the
    one ``load_split`` yields here, so its exact match is not subtractable from
    the GGUF figure. This scores the identical prompts under the same
    postprocessing, which makes the quantisation gap a single controlled
    difference rather than two numbers from two harnesses.
    """

    def __init__(self, model_name: str, device: str = "cuda",
                 precision: str = "fp16"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kw = {"trust_remote_code": True, "device_map": {"": device}}
        if precision == "fp16":
            kw["torch_dtype"] = (torch.float16 if device.startswith("cuda")
                                 else torch.float32)
        elif precision == "4bit":
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16)
        elif precision == "8bit":
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        else:
            raise ValueError(precision)
        self.base = AutoModelForCausalLM.from_pretrained(model_name, **kw).eval()
        self.peft = None

    def set_adapter(self, adapter_dir: Path) -> None:
        from peft import PeftModel
        self.clear_adapter()
        self.peft = PeftModel.from_pretrained(self.base, str(adapter_dir)).eval()

    def clear_adapter(self) -> None:
        if self.peft is not None:
            self.peft.unload()
            self.peft = None

    def complete(self, prompt: str, n_tokens: int) -> str:
        model = self.peft or self.base
        ids = self.tok(prompt, return_tensors="pt",
                       truncation=True, max_length=2048).to(self.device)
        with self.torch.no_grad():
            out = model.generate(**ids, max_new_tokens=n_tokens, do_sample=False,
                                 pad_token_id=self.tok.pad_token_id)
        new = out[0][ids["input_ids"].shape[1]:]
        text = self.tok.decode(new, skip_special_tokens=True)
        # llama.cpp is run with -r "\n"; match that stopping rule exactly
        return text.split("\n")[0].strip()


# --------------------------------------------------------------------------
# phase 1: per-repo LoRA -> GGUF
# --------------------------------------------------------------------------
def prep_repo(repo_id: str, repos_root: Path, adapter_root: Path,
              lcpp: Path, gen, timeout: int) -> dict:
    from c2l.export import convert_to_gguf, export_peft_adapter
    from c2l.git_pipeline import process_repo
    from c2l.pipeline import GeneratedAdapter

    dest = adapter_root / repo_id.replace("/", "__")
    gguf = dest / "adapter.gguf"
    if gguf.exists():
        return {"repo_id": repo_id, "cached": True,
                "gguf_mb": round(gguf.stat().st_size / 1e6, 2)}

    import numpy as np
    import torch

    with time_limit(timeout):
        result = process_repo(repos_root / repo_id, repo_id=repo_id)
    if result.kept_commits < 1:
        return {"repo_id": repo_id, "skipped": "no_commits"}
    endpoint = result.split_boundary_index
    if endpoint < 0:
        endpoint = max(0, min(result.kept_commits - 1,
                              int(round(gen.cfg.walk_fraction * result.kept_commits)) - 1))

    repo_state_0, _ = gen._embed_repo_state(repos_root / repo_id, result.commits[0].sha)
    h = gen._gru.init_hidden(torch.from_numpy(repo_state_0).to(gen.device).unsqueeze(0))
    with torch.no_grad():
        for ci in range(endpoint + 1):
            d = gen.embedder.embed_diff(result.commits[ci].production_code_diff)
            h = gen._gru.step(torch.from_numpy(d).to(gen.device).unsqueeze(0), h)
        ctx = gen._gru.output_norm(h[-1].detach())
        out = gen._head(ctx, task_id=None)

    A = {t: out["A"][t][0].float().cpu().numpy() for t in gen._head.types}
    B = {t: out["B"][t][0].float().cpu().numpy() for t in gen._head.types}
    adapter = GeneratedAdapter(
        repo_id=repo_id, task="assert_rhs", base_model=gen.cfg.base_model,
        target_modules=list(A.keys()), rank=gen._rank, alpha=gen._alpha,
        A=A, B=B, type_dims=dict(gen._type_dims),
        endpoint_sha=result.commits[endpoint].sha, n_commits_walked=endpoint + 1)

    dest.mkdir(parents=True, exist_ok=True)
    export_peft_adapter(adapter, str(dest))
    convert_to_gguf(str(dest), out_path=str(gguf), llama_cpp_dir=str(lcpp))
    return {"repo_id": repo_id, "cached": False, "kept_commits": result.kept_commits,
            "endpoint_index": endpoint,
            "gguf_mb": round(gguf.stat().st_size / 1e6, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits-dir",
                    default=os.path.join(os.environ.get("SCRATCH", ""), "REPO_DATASET"))
    ap.add_argument("--repos-root",
                    default=os.path.join(os.environ.get("SCRATCH", ""),
                                         "REPO_DATASET", "repositories"))
    ap.add_argument("--split", default="cr_test")
    ap.add_argument("--adapter-root", required=True,
                    help="cache dir for per-repo GGUF LoRAs")
    ap.add_argument("--base-gguf", default=os.path.expanduser(
        "~/gguf/qwen2.5-coder-1.5b-Q4_K_M.gguf"))
    ap.add_argument("--llama-cpp", default=os.path.join(os.environ.get("SCRATCH", ""), "llama.cpp"))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--max-per-repo", type=int, default=0,
                    help="cap examples per repo (0 = all)")
    ap.add_argument("--limit-repos", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--repo-timeout", type=int, default=420)
    ap.add_argument("--prep", action="store_true", help="only build GGUF LoRAs")
    ap.add_argument("--backend", choices=("gguf", "fp16", "4bit", "8bit"),
                    default="gguf",
                    help="gguf = llama.cpp Q4_K_M on CPU; the others are "
                         "transformers backends scored on the same items")
    ap.add_argument("--model-name", default="Qwen/Qwen2.5-Coder-1.5B")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    lcpp = Path(args.llama_cpp)
    adapter_root = Path(args.adapter_root)
    repos_root = Path(args.repos_root)

    items = load_split(Path(args.splits_dir), args.split)
    grouped = group_by_repo(items, lambda x: x["repo"])
    repos = list(grouped)
    if args.limit_repos:
        repos = repos[:args.limit_repos]
    # shard by repository so each task owns whole repos (one LoRA per task)
    repos = [r for i, r in enumerate(repos) if i % args.num_shards == args.shard]
    print(f"split={args.split} repos={len(repos)} shard={args.shard}/{args.num_shards}")

    if args.prep:
        from c2l.config import load_config
        from c2l.pipeline import AdapterGenerator
        gen = AdapterGenerator(load_config())
        gen.load()
        rows = []
        for i, repo in enumerate(repos):
            try:
                row = prep_repo(repo, repos_root, adapter_root, lcpp, gen,
                                args.repo_timeout)
            except RepoTimeout as e:
                row = {"repo_id": repo, "skipped": "timeout", "detail": str(e)}
            except Exception as e:
                row = {"repo_id": repo, "error": f"{type(e).__name__}: {e}"}
            rows.append(row)
            print(f"[prep {i+1}/{len(repos)}] {row}", flush=True)
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps({"prep": rows}, indent=2))
        ok = sum(1 for r in rows if "gguf_mb" in r)
        print(f"\nprepared {ok}/{len(rows)} repos")
        return

    # ---------------- scoring ----------------
    entries, per_repo = [], []
    t_start = time.time()
    scorer = (HFScorer(args.model_name, args.device, args.backend)
              if args.backend != "gguf" else None)
    for i, repo in enumerate(repos):
        adir = adapter_root / repo.replace("/", "__")
        needed = adir / ("adapter.gguf" if args.backend == "gguf"
                         else "adapter_model.safetensors")
        if not needed.exists():
            per_repo.append({"repo": repo, "skipped": "no_adapter"})
            print(f"[{i+1}/{len(repos)}] {repo}: no adapter, skipped", flush=True)
            continue
        if scorer is not None:
            scorer.set_adapter(adir)
        ex = grouped[repo]
        if args.max_per_repo:
            ex = ex[:args.max_per_repo]
        hits = 0
        for it in ex:
            try:
                if scorer is not None:
                    raw = scorer.complete(it["prefix"], args.max_new_tokens)
                else:
                    raw = gguf_complete(it["prefix"], args.base_gguf,
                                        str(adir / "adapter.gguf"),
                                        lcpp, args.threads, args.max_new_tokens)
            except Exception as e:
                entries.append({"repo": repo, "error": str(e)[:200]})
                continue
            pred = postprocess_prediction(raw, it["target"])
            em = exact_match(pred, it["target"])
            hits += bool(em)
            entries.append({"repo": repo, "expected": it["target"],
                            "got": pred, "exact_match": bool(em)})
        per_repo.append({"repo": repo, "n": len(ex), "em": hits,
                         "em_pct": round(100.0 * hits / max(len(ex), 1), 2)})
        scored = [e for e in entries if "exact_match" in e]
        running = 100.0 * sum(e["exact_match"] for e in scored) / max(len(scored), 1)
        print(f"[{i+1}/{len(repos)}] {repo}: {hits}/{len(ex)} "
              f"(running EM {running:.1f}%, {time.time()-t_start:.0f}s)", flush=True)
        payload = {
            "split": args.split,
            "backend": ("gguf_Q4_K_M" if args.backend == "gguf"
                        else f"hf_{args.backend}"),
            "device": f"cpu-{args.threads}t" if args.backend == "gguf" else args.device,
            "max_new_tokens": args.max_new_tokens,
            "shard": args.shard, "num_shards": args.num_shards,
            "n_scored": len(scored),
            "exact_match_pct": round(running, 2),
            "per_repo": per_repo, "entries": entries,
        }
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(payload, indent=2))

    scored = [e for e in entries if "exact_match" in e]
    label = "GGUF Q4_K_M" if args.backend == "gguf" else f"HF {args.backend}"
    print(f"\n=== {args.split} {label}: "
          f"{sum(e['exact_match'] for e in scored)}/{len(scored)} = "
          f"{100.0*sum(e['exact_match'] for e in scored)/max(len(scored),1):.2f}% EM ===")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
