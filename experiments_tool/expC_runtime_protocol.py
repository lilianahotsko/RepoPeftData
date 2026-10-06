"""Tool Experiment C: one runtime protocol across GPU and CPU backends.

Addresses the ambiguity in the current latency tables, where cold model
loading, prefill, and decode are conflated into single numbers (the GGUF
figures especially, because that backend shells out to llama.cpp and so
reloads the base model on *every* call).

For every backend we report four quantities, measured separately and never
summed into one cell:

  * load_s        -- cold model load: nothing resident -> ready to generate.
  * prefill_s     -- time to first token at a fixed prompt length, model
                     already resident.
  * decode_tok_s  -- steady-state decode throughput, model already resident.
  * gen_16 / gen_64 -- per-completion generation time at 16 / 64 new tokens,
                     model already resident (prefill + decode, load excluded).

Plus, for reference, ``e2e_cold_64`` = load + prefill + decode, which is what a
one-shot CLI invocation actually costs. Reporting both makes the boundary
explicit instead of hiding it in a footnote.

Protocol is identical across backends: the same real prompts, truncated to the
same token length, the same token budgets, and the same repetition count.

llama.cpp already reports load / prompt-eval / eval separately in its own
perf output, so for the GGUF backend we parse those rather than trusting
subprocess wall time (which would include process startup and model load).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluation.data_utils import load_split


# --------------------------------------------------------------------------
# llama.cpp (CPU) backend
# --------------------------------------------------------------------------
_RE = {
    "load_ms": re.compile(r"load time\s*=\s*([\d.]+)\s*ms"),
    "prefill_ms": re.compile(r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens"),
    "decode_ms": re.compile(r"\beval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*runs"),
}


def _last(pattern: re.Pattern, blob: str):
    """Return the final match, not the first.

    With ``--lora`` llama.cpp emits more than one perf block and the earliest
    one is all zeros, so searching from the start silently yields load=0.0 ms
    and prefill=0.0 ms while the wall clock says otherwise.
    """
    found = pattern.findall(blob)
    return found[-1] if found else None


def _llama_bin(lcpp: Path) -> Path:
    for name in ("llama-completion", "llama-cli"):
        p = lcpp / "build" / "bin" / name
        if p.exists():
            return p
    raise SystemExit(f"no llama-completion/llama-cli under {lcpp}/build/bin")


#: Flag sets tried in order -- llama.cpp's CLI surface shifts between builds
#: (``-no-cnv`` is rejected by newer llama-cli, ``--no-warmup`` is absent from
#: older ones), so fall back rather than silently reporting nothing.
_FLAG_VARIANTS = (["-no-cnv", "--no-warmup"], ["--no-warmup"], ["-no-cnv"], [])


def run_gguf(prompt: str, n_tokens: int, base_gguf: str, lora_gguf: str | None,
             lcpp: Path, threads: int, ngl: int | None = None) -> dict:
    """One llama.cpp invocation; returns its self-reported timing breakdown."""
    binary = str(_llama_bin(lcpp))
    # --ignore-eos: the adapter is trained to emit a short assertion RHS and
    # stop, so without this the model hits EOS after a token or two and
    # max_new_tokens never binds -- decode throughput would then be measured
    # over ~1 token and come out meaningless.
    base = [binary, "-m", base_gguf, "-p", prompt,
            "-n", str(n_tokens), "-t", str(threads), "--temp", "0",
            "--ignore-eos"]
    if lora_gguf:
        base += ["--lora", lora_gguf]
    if ngl is not None:
        base += ["-ngl", str(ngl)]

    for flags in _FLAG_VARIANTS:
        t0 = time.perf_counter()
        res = subprocess.run(base + flags, capture_output=True, text=True)
        wall = time.perf_counter() - t0
        blob = res.stderr + res.stdout
        if _last(_RE["prefill_ms"], blob):
            break   # got a parseable timing breakdown
    else:
        return {"wall_s": wall, "parse_failed": blob[-800:]}
    out_flags = flags
    out = {"wall_s": wall, "flags": " ".join(out_flags) or "(none)"}
    m = _last(_RE["load_ms"], blob)
    if m:
        out["load_s"] = float(m) / 1000.0
    m = _last(_RE["prefill_ms"], blob)
    if m:
        out["prefill_s"] = float(m[0]) / 1000.0
        out["prefill_tokens"] = int(m[1])
    m = _last(_RE["decode_ms"], blob)
    if m:
        ms, runs = float(m[0]), int(m[1])
        out["decode_s"] = ms / 1000.0
        out["decode_runs"] = runs
        out["decode_tok_s"] = runs / (ms / 1000.0) if ms > 0 else 0.0
    return out


# --------------------------------------------------------------------------
# transformers (GPU / CPU) backends
# --------------------------------------------------------------------------
def warm_page_cache(paths: list[Path]) -> None:
    """Read model files so every backend's load is timed with a warm page cache.

    Without this, whichever backend runs first pays the disk read and the rest
    look artificially fast -- the ordering artifact that makes load times
    incomparable. Truly cold-cache numbers would need to drop the page cache,
    which is root-only on a shared cluster, so we standardise on warm instead
    and say so.
    """
    for p in paths:
        try:
            with open(p, "rb") as fh:
                while fh.read(1 << 24):
                    pass
        except OSError:
            pass


def run_hf(backend: str, prompts: list[str], model_name: str, device: str,
           adapter_dir: str | None, tok_budget: tuple[int, int],
           threads: int, load_reps_n: int = 3,
           merge_adapter: bool = False) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if threads:
        torch.set_num_threads(threads)
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()

    def _sync():
        if use_cuda:
            torch.cuda.synchronize()

    kw = {"trust_remote_code": True}
    if backend == "hf":
        kw["torch_dtype"] = torch.float16 if use_cuda else torch.float32
    elif backend == "4bit":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16)
    elif backend == "8bit":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    else:
        raise ValueError(backend)

    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # Initialise the CUDA context *before* timing, so the load measurement is
    # weight loading rather than one-off driver setup for whichever backend
    # happens to run first.
    if use_cuda:
        torch.zeros(1, device=device)
        _sync()

    # ---- load (weights -> ready to generate), warm page cache ----
    _sync()
    def load_once():
        # every backend loads through the same accelerate path, so load times
        # are comparable: a CPU materialisation followed by .to(device) would
        # make the unquantised backend look slower for reasons unrelated to the
        # weights.
        _sync()
        t0 = time.perf_counter()
        m = AutoModelForCausalLM.from_pretrained(
            model_name, device_map={"": device}, **kw)
        if adapter_dir:
            from peft import PeftModel
            m = PeftModel.from_pretrained(m, adapter_dir)
            if merge_adapter:
                # folding BA into W is mathematically identical but removes the
                # per-step unfused LoRA matmuls that dominate decode for a model
                # this small. Timed inside the load: it is session setup cost.
                m = m.merge_and_unload()
        m.eval()
        _sync()
        return m, time.perf_counter() - t0

    # a single load is too noisy to report: the same backend has come out at
    # 1.3 s and 8.2 s across runs, so repeat it and take the median. Reps after
    # the first are warm-cache, which is the state the page-cache warming is
    # meant to standardise on anyway.
    load_reps = []
    for rep in range(max(load_reps_n, 1)):
        model, dt = load_once()
        load_reps.append(round(dt, 4))
        if rep < load_reps_n - 1:
            del model
            if use_cuda:
                torch.cuda.empty_cache()
    load_s = float(st.median(load_reps))

    def gen(ids, n_new):
        x = torch.tensor([ids], device=device)
        _sync()
        t = time.perf_counter()
        with torch.no_grad():
            # min_new_tokens pins the decode length: the adapted model emits a
            # short assertion RHS then EOS, so without this the 16- and
            # 64-token cases both stop after a couple of tokens and the timings
            # collapse onto each other.
            model.generate(x, max_new_tokens=n_new, min_new_tokens=n_new,
                           do_sample=False, pad_token_id=tok.pad_token_id)
        _sync()
        return time.perf_counter() - t

    enc = [tok.encode(p, add_special_tokens=False) for p in prompts]
    # warm up so the first timed call is not paying kernel/allocator setup
    for _ in range(2):
        gen(enc[0], 4)

    n_lo, n_hi = tok_budget
    prefill, g_lo, g_hi = [], [], []
    for ids in enc:
        prefill.append(gen(ids, 1))
        g_lo.append(gen(ids, n_lo))
        g_hi.append(gen(ids, n_hi))

    import torch as _t
    peak = (_t.cuda.max_memory_allocated() / 1e6) if use_cuda else 0.0
    dec_tok_s = [(n_hi - 1) / max(h - p, 1e-9) for h, p in zip(g_hi, prefill)]
    return {
        "load_s": round(load_s, 3),
        "load_reps_s": load_reps,
        "prefill_s": round(float(np.mean(prefill)), 4),
        "prefill_tokens": int(np.mean([len(e) for e in enc])),
        f"gen_{n_lo}_s": round(float(np.mean(g_lo)), 4),
        f"gen_{n_hi}_s": round(float(np.mean(g_hi)), 4),
        "decode_tok_s": round(float(np.mean(dec_tok_s)), 1),
        "e2e_cold_64_s": round(load_s + float(np.mean(g_hi)), 3),
        "peak_gpu_mem_mb": round(peak, 1),
        "n_prompts": len(prompts),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backends", default="hf,4bit,8bit",
                    help="comma list of hf,4bit,8bit,gguf")
    ap.add_argument("--model-name", default="Qwen/Qwen2.5-Coder-1.5B")
    ap.add_argument("--splits-dir",
                    default=os.path.join(os.environ.get("SCRATCH", ""), "REPO_DATASET"))
    ap.add_argument("--split", default="cr_test")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--n-prompts", type=int, default=8)
    ap.add_argument("--prompt-tokens", type=int, default=355,
                    help="truncate every prompt to this many tokens so all "
                         "backends are compared at one prompt length")
    ap.add_argument("--tok-lo", type=int, default=16)
    ap.add_argument("--tok-hi", type=int, default=64)
    ap.add_argument("--base-gguf", default=None)
    ap.add_argument("--lora-gguf", default=None)
    ap.add_argument("--adapter-dir", default=None)
    ap.add_argument("--llama-cpp", default=os.path.join(os.environ.get("SCRATCH", ""), "llama.cpp"))
    ap.add_argument("--prompts-file",
                    help="replay prompts dumped by --dump-prompts instead of "
                         "reading the split (for running off-cluster)")
    ap.add_argument("--dump-prompts",
                    help="write the prompt set to this path and exit")
    ap.add_argument("--ngl", type=int, default=None,
                    help="llama.cpp layers to offload to GPU; 0 forces CPU-only. "
                         "On macOS llama.cpp uses Metal by default, so pass 0 "
                         "for a genuine CPU number.")
    ap.add_argument("--merge-adapter", action="store_true",
                    help="fold the LoRA into the base weights before "
                         "timing (fp16 only; bitsandbytes cannot merge)")
    ap.add_argument("--load-reps", type=int, default=3,
                    help="repeat the model load this many times and report the "
                         "median; a single load varies by seconds")
    ap.add_argument("--warm-cache", action="store_true",
                    help="read model files before timing so load times are "
                         "comparable across backends (removes the ordering "
                         "artifact from the OS page cache)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.warm_cache:
        paths = []
        snap = Path(os.path.expanduser("~/.cache/huggingface/hub"))
        paths += list(snap.glob("models--Qwen--Qwen2.5-Coder-1.5B/snapshots/*/*.safetensors"))
        if args.base_gguf:
            paths.append(Path(args.base_gguf))
        # the adapter too, otherwise its first read from /project is charged to
        # the adapter-attached load time and not to the base one
        if args.adapter_dir:
            paths += list(Path(args.adapter_dir).glob("*.safetensors"))
        if args.lora_gguf:
            paths.append(Path(args.lora_gguf))
        print(f"warming page cache for {len(paths)} file(s)")
        warm_page_cache(paths)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)

    if args.prompts_file:
        # replaying the cluster's exact prompts is what makes a laptop run
        # comparable to a cluster run: same content, same token counts
        prompts = json.loads(Path(args.prompts_file).read_text())["prompts"]
        print(f"{len(prompts)} prompts replayed from {args.prompts_file}")
    else:
        prompts = []
        for it in load_split(Path(args.splits_dir), args.split):
            ids = tok.encode(it["prefix"], add_special_tokens=False)
            if len(ids) < args.prompt_tokens:
                continue
            prompts.append(tok.decode(ids[-args.prompt_tokens:]))
            if len(prompts) >= args.n_prompts:
                break
        print(f"{len(prompts)} prompts, each {args.prompt_tokens} tokens")

    if args.dump_prompts:
        Path(args.dump_prompts).write_text(json.dumps(
            {"prompt_tokens": args.prompt_tokens, "split": args.split,
             "prompts": prompts}, indent=2))
        print(f"wrote {args.dump_prompts}")
        return

    results = {
        "protocol": {
            "prompt_tokens": args.prompt_tokens, "n_prompts": len(prompts),
            "tok_lo": args.tok_lo, "tok_hi": args.tok_hi,
            "threads": args.threads, "split": args.split,
            "merge_adapter": args.merge_adapter,
            "note": "generation columns exclude model load; load reported separately",
        },
        "backends": {},
    }

    for backend in [b.strip() for b in args.backends.split(",") if b.strip()]:
        print(f"\n=== {backend} ===", flush=True)
        try:
            if backend == "gguf":
                if not args.base_gguf:
                    raise SystemExit("gguf backend needs --base-gguf")
                lcpp = Path(args.llama_cpp)
                runs = {n: [] for n in (args.tok_lo, args.tok_hi)}
                for p in prompts:
                    for n in (args.tok_lo, args.tok_hi):
                        runs[n].append(run_gguf(p, n, args.base_gguf,
                                                args.lora_gguf, lcpp,
                                                args.threads or 8, args.ngl))
                def agg(key, n):
                    vals = [r[key] for r in runs[n] if key in r]
                    return round(float(st.mean(vals)), 4) if vals else None
                # llama.cpp's own load/prompt-eval counters are unusable once
                # --lora is applied: it then reports load=0.59ms,
                # prompt-eval=0.00ms for a few hundred tokens, and attributes
                # two thirds of the run to "unaccounted time". So derive the
                # breakdown from wall clock by differencing, which treats the
                # base and adapter cases identically:
                #   cold start  = wall(1-token prompt, 1 new token)
                #   decode rate = (hi - lo) / [wall(P, hi) - wall(P, lo)]
                #   prefill     = wall(P, lo) - cold start - lo / decode rate
                boot = [run_gguf("\n", 1, args.base_gguf, args.lora_gguf,
                                 lcpp, args.threads or 8, args.ngl)["wall_s"]
                        for _ in range(max(args.load_reps, 1))]
                cold_start = float(st.median(boot))
                w_lo, w_hi = agg("wall_s", args.tok_lo), agg("wall_s", args.tok_hi)
                dec_rate = ((args.tok_hi - args.tok_lo) / (w_hi - w_lo)
                            if w_hi and w_lo and w_hi > w_lo else None)
                prefill = (max(w_lo - cold_start - args.tok_lo / dec_rate, 0.0)
                           if dec_rate else None)
                row = {
                    "device": f"cpu-{args.threads or 8}t",
                    "load_s": round(cold_start, 4),
                    "load_reps_s": [round(b, 4) for b in boot],
                    "prefill_s": round(prefill, 4) if prefill is not None else None,
                    "prefill_tokens": agg("prefill_tokens", args.tok_hi),
                    f"gen_{args.tok_lo}_s": None,
                    f"gen_{args.tok_hi}_s": None,
                    "decode_tok_s": round(dec_rate, 4) if dec_rate else None,
                    "n_prompts": len(prompts),
                    "timing_source": "wall-clock differencing",
                }
                if dec_rate:
                    for n in (args.tok_lo, args.tok_hi):
                        row[f"gen_{n}_s"] = round(prefill + n / dec_rate, 4)
                    row["e2e_cold_64_s"] = round(
                        cold_start + row[f"gen_{args.tok_hi}_s"], 3)
                row["subprocess_wall_64_s"] = w_hi
                row[f"subprocess_wall_{args.tok_lo}_s"] = w_lo
                # llama.cpp's self-reported figures, valid for the base model
                # only, kept so the two accountings can be compared.
                row["self_reported"] = {
                    "load_s": agg("load_s", args.tok_hi),
                    "prefill_s": agg("prefill_s", args.tok_hi),
                    "decode_tok_s": agg("decode_tok_s", args.tok_hi),
                }
                # keep the per-prompt values: a mean alone hides the spread
                # that shows up when the node is shared with other jobs, and
                # prefill+decode must reconcile with decode_tok_s.
                row["raw"] = {
                    str(n): [{k: r.get(k) for k in
                              ("load_s", "prefill_s", "prefill_tokens",
                               "decode_s", "decode_runs", "decode_tok_s",
                               "wall_s")}
                             for r in runs[n]]
                    for n in (args.tok_lo, args.tok_hi)
                }
                results["backends"][backend] = row
            else:
                row = run_hf(backend, prompts, args.model_name, args.device,
                             args.adapter_dir, (args.tok_lo, args.tok_hi),
                             args.threads, args.load_reps, args.merge_adapter)
                row["device"] = args.device if args.device != "cpu" else f"cpu-{args.threads or 8}t"
                results["backends"][backend] = row
            print(json.dumps(results["backends"][backend], indent=2), flush=True)
        except Exception as e:
            results["backends"][backend] = {"error": f"{type(e).__name__}: {e}"}
            print(f"  FAILED: {e}", flush=True)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))

    print("\n=== SUMMARY ===")
    for b, r in results["backends"].items():
        if "error" in r:
            print(f"  {b:6s} ERROR {r['error'][:60]}")
            continue
        print(f"  {b:6s} {r.get('device','?'):10s} load={r.get('load_s')}s "
              f"prefill={r.get('prefill_s')}s decode={r.get('decode_tok_s')}tok/s "
              f"gen16={r.get(f'gen_{args.tok_lo}_s')}s gen64={r.get(f'gen_{args.tok_hi}_s')}s")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
