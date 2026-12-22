#!/usr/bin/env python3
"""Code2LoRA v2 evaluation on the cross-file tasks with conditioning controls.

``--ctx-mode``:
  own        adapter generated from the item's repository (at the item's commit for T2)
  swap       adapter generated from the next repository in the sorted eval set
  none       learned base LoRA only (no generated part)
  constant   generated from an all-zero slot (no repository information)
  stale      T2: generated from the anchor snapshot instead of the item's commit
  recompute  T2: alias of own (full re-encode at the item's commit)

``--prompt-ctx oracle`` additionally puts the oracle context in the prompt.

    python evaluation/run_code2lora_v2_eval.py --ckpt $V2/g2/tokens_ce_kl/best.pt \
        --split cr_val --per-repo 40 --ctx-mode own --out-dir $V2/eval/g2/tokens_ce_kl/cr_own
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hypernetwork"))
from code2lora_v2 import lora as L  # noqa: E402
from code2lora_v2.data import load_items, prompt_ids  # noqa: E402
from code2lora_v2.encoder import expand_to_modules  # noqa: E402
from code2lora_v2.gen import complete_bodies, complete_lines, score, summarize  # noqa: E402
from code2lora_v2.repo_inputs import RepoInputs  # noqa: E402
from code2lora_v2.train_static import build_model  # noqa: E402


@torch.no_grad()
def generate_for(hyper, rin, repo, commit, mode, specs):
    if mode == "constant":
        slots = torch.zeros(1, 1, hyper.d, device="cuda")
        gen = hyper(slots, None)
    else:
        x = rin.get(repo, commit)
        s, _ = hyper.enc(x)
        gen = hyper(s.unsqueeze(0), None)
    A, B = expand_to_modules(gen, specs, torch.zeros(1, dtype=torch.long, device="cuda"))
    return {k: v[0] for k, v in A.items()}, {k: v[0] for k, v in B.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--task", default="t1")
    ap.add_argument("--split", default="cr_val")
    ap.add_argument("--per-repo", type=int, default=0)
    ap.add_argument("--max-repos", type=int, default=0)
    ap.add_argument("--repos-file", default="")
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--ctx-mode", default="own",
                    choices=["own", "swap", "none", "constant", "stale", "recompute"])
    ap.add_argument("--prompt-ctx", choices=["none", "oracle"], default="none")
    ap.add_argument("--oracle-field", default="oracle_context")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--gen", choices=["line", "body"], default="line",
                    help="body: complete the whole function body (T3).")
    ap.add_argument("--shard-i", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    targs = argparse.Namespace(**ck["args"])
    tok, model, mods, specs, hyper = build_model(targs)
    hyper.load_state_dict(ck["hyper"])
    hyper.eval()
    L.load_base_state(mods, ck["base"])
    model.eval()
    rin = RepoInputs(targs.repr, model, tok, targs.max_files, targs.file_tokens,
                     targs.state_layer)

    repos = [l.strip() for l in open(args.repos_file) if l.strip()] if args.repos_file else None
    df = load_items(args.task, args.split, repos=repos, per_repo=args.per_repo,
                    clean=args.clean, seed=args.seed, max_repos=args.max_repos)
    all_repos = sorted(df["repo_id"].unique())
    partner = {r: all_repos[(i + 1) % len(all_repos)] for i, r in enumerate(all_repos)}
    mine = set(all_repos[args.shard_i::args.num_shards])
    df = df[df["repo_id"].isin(mine)].reset_index(drop=True)
    print(f"[c2l2-eval] {args.task}/{args.split} mode={args.ctx_mode} prompt={args.prompt_ctx}: "
          f"{len(df)} items / {len(mine)} repos", flush=True)

    t0 = time.time()
    gen_sec = 0.0
    rows = []
    keys = ["repo_id", "commit_sha"] if args.task == "t2" else ["repo_id"]
    for key, g in df.groupby(keys, sort=True):
        repo = key[0] if isinstance(key, tuple) else key
        commit = g["commit_sha"].iloc[0] if args.task == "t2" else None
        if args.ctx_mode == "stale":
            commit = g["anchor_sha"].iloc[0]
        src = partner[repo] if args.ctx_mode == "swap" else repo
        if args.ctx_mode == "swap" and args.task == "t2":
            commit = None
        if args.ctx_mode == "none":
            L.clear_generated(mods)
        else:
            tg = time.time()
            A, B = generate_for(hyper, rin, src, commit, args.ctx_mode, specs)
            torch.cuda.synchronize()
            gen_sec += time.time() - tg
            L.set_generated(mods, A, B)
        prompts = [prompt_ids(tok, r.path, r.prefix,
                              getattr(r, args.oracle_field) if args.prompt_ctx == "oracle" else None,
                              targs.max_prompt_tokens, targs.max_ctx_tokens)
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
    L.clear_generated(mods)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"shard{args.shard_i}of{args.num_shards}"
    with open(out / f"preds_{tag}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    m = {"all": summarize(rows), "clean": summarize([r for r in rows if r["clean"]]),
         "args": vars(args), "seconds": round(time.time() - t0, 1),
         "adapter_gen_seconds": round(gen_sec, 2)}
    (out / f"metrics_{tag}.json").write_text(json.dumps(m, indent=2))
    print(json.dumps({k: m[k] for k in ("all", "clean", "seconds", "adapter_gen_seconds")},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
