#!/usr/bin/env python3
"""Cross-file completion evaluation (T1 / T2) for inference-only and LoRA conditions.

Conditions (``--cond``):
  base      pretrained backbone, file prefix only
  oracle    pretrained backbone with the item's oracle context (definition-file digests)
  longctx   pretrained backbone with every other file's API digest in the prompt
            (``--max-ctx-tokens`` up to 28K; ``--max-prompt-tokens`` up to 32K)
  adapter   a LoRA from ``train_lora_baseline.py``: one ``adapter.pt`` (shared) or a
            directory of per-repo ``<owner>__<name>.pt`` files

    python evaluation/run_crossfile_eval.py --task t1 --split ir_val --per-repo 20 \
        --cond oracle --out-dir $V2/eval/g1/oracle
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hypernetwork"))
from code2lora_v2 import lora as L  # noqa: E402
from code2lora_v2.data import (DEFAULT_MAX_CTX_TOKENS, DEFAULT_MAX_PROMPT_TOKENS,  # noqa: E402
                               load_items, prompt_ids, repo_digests, slug)
from code2lora_v2.gen import complete_bodies, complete_lines, score, summarize  # noqa: E402

MODEL = "Qwen/Qwen2.5-Coder-1.5B"


def load_backbone(name: str = MODEL):
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").cuda().eval()
    return tok, model


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="t1")
    ap.add_argument("--split", default="ir_val")
    ap.add_argument("--per-repo", type=int, default=0)
    ap.add_argument("--max-repos", type=int, default=0)
    ap.add_argument("--repos-file", default="")
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--cond", choices=["base", "oracle", "longctx", "adapter"], required=True)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--oracle-field", default="oracle_context",
                    help="Column used as prompt context for --cond oracle (e.g. "
                         "oracle_context_v2, rag_context).")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--max-prompt-tokens", type=int, default=DEFAULT_MAX_PROMPT_TOKENS)
    ap.add_argument("--max-ctx-tokens", type=int, default=DEFAULT_MAX_CTX_TOKENS)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--gen", choices=["line", "body"], default="line",
                    help="body: complete the whole function body (T3).")
    ap.add_argument("--shard-i", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    repos = None
    if args.repos_file:
        repos = [l.strip() for l in open(args.repos_file) if l.strip()]
    df = load_items(args.task, args.split, repos=repos, per_repo=args.per_repo,
                    clean=args.clean, seed=args.seed, max_repos=args.max_repos)
    all_repos = sorted(df["repo_id"].unique())
    mine = set(all_repos[args.shard_i::args.num_shards])
    df = df[df["repo_id"].isin(mine)].reset_index(drop=True)
    print(f"[eval] {args.task}/{args.split} cond={args.cond}: {len(df)} items, "
          f"{len(mine)} repos (shard {args.shard_i}/{args.num_shards})", flush=True)

    tok, model = load_backbone(args.model)
    mods = None
    adapter = Path(args.adapter) if args.adapter else None
    if args.cond == "adapter":
        meta = json.loads((adapter / "meta.json" if adapter.is_dir() else
                           adapter.with_suffix(".json")).read_text())
        mods = L.install(model, meta["targets"], meta["rank"], meta["alpha"])
        if adapter.is_file():
            L.load_base_state(mods, torch.load(adapter, map_location="cpu"))

    t0 = time.time()
    rows = []
    for repo, g in df.groupby("repo_id", sort=True):
        if args.cond == "adapter" and adapter.is_dir():
            f = adapter / f"{slug(repo)}.pt"
            if not f.exists():
                print(f"  [skip] no adapter for {repo}", flush=True)
                continue
            L.load_base_state(mods, torch.load(f, map_location="cpu"))
        if args.cond == "longctx":
            ctxs = []
            for commit, gc in g.groupby("commit_sha", sort=False):
                dg = repo_digests(repo, None if args.task == "t1" else commit)
                for r in gc.itertuples():
                    ctxs.append((r.Index, "\n\n".join(f"# {p}\n{d}" for p, _s, d in dg
                                                     if p != r.path and d.strip())))
            ctx_of = dict(ctxs)
        prompts = [prompt_ids(tok, r.path, r.prefix,
                              getattr(r, args.oracle_field) if args.cond == "oracle" else
                              ctx_of[r.Index] if args.cond == "longctx" else None,
                              args.max_prompt_tokens, args.max_ctx_tokens)
                   for r in g.itertuples()]
        if args.gen == "body":
            preds = complete_bodies(model, tok, prompts, list(g["prefix"]),
                                    batch_size=max(1, args.batch_size // 2))
        else:
            preds = complete_lines(model, tok, prompts, batch_size=args.batch_size)
        for r, p in zip(g.itertuples(), preds):
            rows.append({"task_id": r.task_id, "repo_id": r.repo_id, "pred": p,
                         "target": r.target, "clean": not bool(r.target_in_train_repo),
                         "name_imported": bool(r.name_imported),
                         **score(p, r.target, r.identifier)})

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"shard{args.shard_i}of{args.num_shards}"
    with open(out / f"preds_{tag}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    m = {"all": summarize(rows), "clean": summarize([r for r in rows if r["clean"]]),
         "args": vars(args), "seconds": round(time.time() - t0, 1)}
    (out / f"metrics_{tag}.json").write_text(json.dumps(m, indent=2))
    print(json.dumps({k: m[k] for k in ("all", "clean", "seconds")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
