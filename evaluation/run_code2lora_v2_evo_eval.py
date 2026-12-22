#!/usr/bin/env python3
"""Code2LoRA-Evo v2 evaluation on T2 (change-dependent completion).

``--ctx-mode``:
  own          incremental memory (per-blob cache, commits visited in order) + change-log
  recompute    full re-encode of every file at the item's commit (no cache) + change-log
  memory_only  incremental memory without the change-log
  stale        memory and change-log at the anchor commit (snapshot adapter)
  none         learned base LoRA only

Reports EM / ES / identifier match and the fraction of files re-encoded (cost).

    python evaluation/run_code2lora_v2_evo_eval.py --ckpt $V2/evo/evo_v2/best.pt \
        --split ir_test --ctx-mode own --out-dir $V2/evo/eval/evo_v2/ir_test_own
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
from code2lora_v2.gen import complete_lines, score, summarize  # noqa: E402
from code2lora_v2.train_evo import EvoInputs, build_evo  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--task", default="t2")
    ap.add_argument("--split", default="ir_test")
    ap.add_argument("--per-repo", type=int, default=0)
    ap.add_argument("--max-repos", type=int, default=0)
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--ctx-mode", default="own",
                    choices=["own", "recompute", "memory_only", "stale", "none"])
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--shard-i", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    targs = argparse.Namespace(**ck["args"])
    tok, model, mods, specs, hyper = build_evo(targs)
    hyper.load_state_dict(ck["hyper"])
    hyper.eval()
    L.load_base_state(mods, ck["base"])
    model.eval()
    ein = EvoInputs(model, tok, targs.max_files, targs.file_tokens, targs.state_layer,
                    targs.changelog)

    df = load_items(args.task, args.split, per_repo=args.per_repo, clean=args.clean,
                    seed=args.seed, max_repos=args.max_repos)
    repos = sorted(df["repo_id"].unique())
    mine = set(repos[args.shard_i::args.num_shards])
    df = df[df["repo_id"].isin(mine)].sort_values(["repo_id", "commit_index"]).reset_index(drop=True)
    print(f"[evo-eval] {args.task}/{args.split} mode={args.ctx_mode}: {len(df)} items / "
          f"{len(mine)} repos", flush=True)

    t0, gen_sec, rows = time.time(), 0.0, []
    for (repo, commit), g in df.groupby(["repo_id", "commit_sha"], sort=False):
        if args.ctx_mode == "none":
            L.clear_generated(mods)
        else:
            c = g["anchor_sha"].iloc[0] if args.ctx_mode == "stale" else commit
            tg = time.time()
            with torch.no_grad():
                x = ein.get(repo, c, use_cache=args.ctx_mode != "recompute",
                            changelog=args.ctx_mode != "memory_only")
                s, _ = hyper.enc(x)
                gen = hyper(s.unsqueeze(0), None)
                A, B = expand_to_modules(gen, specs, torch.zeros(1, dtype=torch.long, device="cuda"))
            torch.cuda.synchronize()
            gen_sec += time.time() - tg
            L.set_generated(mods, {k: v[0] for k, v in A.items()}, {k: v[0] for k, v in B.items()})
        prompts = [prompt_ids(tok, r.path, r.prefix, None, targs.max_prompt_tokens)
                   for r in g.itertuples()]
        preds = complete_lines(model, tok, prompts, batch_size=args.batch_size)
        for r, p in zip(g.itertuples(), preds):
            rows.append({"task_id": r.task_id, "repo_id": r.repo_id, "pred": p, "target": r.target,
                         "clean": not bool(r.target_in_train_repo), **score(p, r.target, r.identifier)})
    L.clear_generated(mods)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"shard{args.shard_i}of{args.num_shards}"
    with open(out / f"preds_{tag}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    m = {"all": summarize(rows), "clean": summarize([r for r in rows if r["clean"]]),
         "args": vars(args), "seconds": round(time.time() - t0, 1),
         "adapter_gen_seconds": round(gen_sec, 2),
         "encoded_file_frac": round(ein.encoded_files / max(ein.requested_files, 1), 4),
         "encoded_files": ein.encoded_files, "requested_files": ein.requested_files}
    (out / f"metrics_{tag}.json").write_text(json.dumps(m, indent=2))
    print(json.dumps({k: m[k] for k in ("all", "clean", "seconds", "encoded_file_frac")}, indent=2),
          flush=True)


if __name__ == "__main__":
    main()
