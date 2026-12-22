#!/usr/bin/env python3
"""LoRA baselines on the cross-file tasks: one shared LoRA, or one LoRA per repository.

Objective per item (target tokens only):

    ce_weight * CE(target | file prefix; LoRA)
  + kl_weight * KL(teacher || student)

The teacher is the bare backbone given the item's oracle context; the student is the
LoRA model without it (context distillation). In ``per_repo`` mode,
``--digest-lm-weight`` adds next-token loss on the repo's own HEAD API digest, so the
adapter also reads the repository's API.

    python hypernetwork/code2lora_v2/train_lora_baseline.py --mode shared \
        --objective ce_kl --out-dir $V2/g1/slora_kl
    python hypernetwork/code2lora_v2/train_lora_baseline.py --mode per_repo \
        --repos-file $V2/g1/repos.txt --objective ce_kl --digest-lm-weight 0.5 \
        --out-dir $V2/g1/plora_kl
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from code2lora_v2 import lora as L  # noqa: E402
from code2lora_v2.data import (DEFAULT_MAX_CTX_TOKENS, DEFAULT_MAX_PROMPT_TOKENS,  # noqa: E402
                               collate_lm, is_test_path, load_items, prompt_ids,
                               repo_digests, slug, target_ids, write_json)

MODEL = "Qwen/Qwen2.5-Coder-1.5B"


def target_logits(model, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Logits [N, V] (fp32) at the positions that predict label tokens, in order."""
    h = model.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
                    ).last_hidden_state
    lab = batch["labels"]
    pos = (lab[:, 1:] != -100).nonzero(as_tuple=False)
    hs = h[pos[:, 0], pos[:, 1]]
    return model.lm_head(hs).float(), lab[:, 1:][pos[:, 0], pos[:, 1]]


def make_examples(tok, df, args) -> List[dict]:
    ex = []
    for r in df.itertuples():
        t = target_ids(tok, r.target)
        ex.append({
            "student": prompt_ids(tok, r.path, r.prefix, None, args.max_prompt_tokens),
            "teacher": (prompt_ids(tok, r.path, r.prefix, getattr(r, args.oracle_field),
                                   args.max_prompt_tokens, args.max_ctx_tokens)
                        if args.kl_weight > 0 else None),
            "target": t, "kind": "item"})
    return ex


def digest_examples(tok, repo: str, chunk_tokens: int = 1024) -> List[dict]:
    text = "\n\n".join(d for p, _s, d in repo_digests(repo) if d and not is_test_path(p))
    ids = tok(text, add_special_tokens=False)["input_ids"]
    return [{"student": [], "teacher": None, "target": ids[i: i + chunk_tokens], "kind": "digest"}
            for i in range(0, len(ids), chunk_tokens) if len(ids[i: i + chunk_tokens]) > 32]


def train(model, tok, mods, examples: List[dict], args, log_prefix: str = "") -> Dict:
    params = list(L.base_parameters(mods))
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.999))
    steps_per_epoch = math.ceil(len(examples) / args.batch_size)
    total = max(1, steps_per_epoch * args.epochs // args.grad_accum)
    warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    rng = random.Random(args.seed)
    model.train()
    step, t0, hist = 0, time.time(), []
    for ep in range(args.epochs):
        rng.shuffle(examples)
        for bi in range(steps_per_epoch):
            b = examples[bi * args.batch_size: (bi + 1) * args.batch_size]
            items = [e for e in b if e["kind"] == "item"]
            digs = [e for e in b if e["kind"] == "digest"]
            loss = torch.zeros((), device="cuda")
            logs = {}
            if items:
                sb = {k: v.cuda() for k, v in collate_lm([e["student"] for e in items],
                                                         [e["target"] for e in items], pad).items()}
                s_logits, labels = target_logits(model, sb)
                ce = F.cross_entropy(s_logits, labels)
                loss = loss + args.ce_weight * ce
                logs["ce"] = ce.item()
                if args.kl_weight > 0:
                    tb = {k: v.cuda() for k, v in collate_lm([e["teacher"] for e in items],
                                                             [e["target"] for e in items], pad).items()}
                    with torch.no_grad(), L.disabled(mods):
                        t_logits, _ = target_logits(model, tb)
                    kl = F.kl_div(F.log_softmax(s_logits, -1), F.log_softmax(t_logits, -1),
                                  log_target=True, reduction="batchmean")
                    loss = loss + args.kl_weight * kl
                    logs["kl"] = kl.item()
            if digs and args.digest_lm_weight > 0:
                db = {k: v.cuda() for k, v in collate_lm([[] for _ in digs],
                                                         [e["target"] for e in digs], pad).items()}
                d_logits, d_labels = target_logits(model, db)
                dl = F.cross_entropy(d_logits, d_labels)
                loss = loss + args.digest_lm_weight * dl
                logs["digest"] = dl.item()
            (loss / args.grad_accum).backward()
            if (bi + 1) % args.grad_accum == 0 or bi == steps_per_epoch - 1:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % args.log_every == 0:
                    logs.update(step=step, ep=ep, lr=sched.get_last_lr()[0],
                                sec=round(time.time() - t0, 1))
                    hist.append(logs)
                    print(f"{log_prefix}{json.dumps(logs)}", flush=True)
    model.eval()
    return {"steps": step, "seconds": round(time.time() - t0, 1), "log": hist[-5:]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["shared", "per_repo"], required=True)
    ap.add_argument("--task", default="t1")
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--repos-file", default="")
    ap.add_argument("--max-repos", type=int, default=0)
    ap.add_argument("--max-items", type=int, default=0, help="Shared mode: cap on train items.")
    ap.add_argument("--objective", choices=["ce", "kl", "ce_kl"], default="ce_kl")
    ap.add_argument("--oracle-field", default="oracle_context",
                    help="Task column used as the teacher's prompt context.")
    ap.add_argument("--kl-weight", type=float, default=None)
    ap.add_argument("--digest-lm-weight", type=float, default=0.0)
    ap.add_argument("--digest-only", action="store_true",
                    help="per_repo: train on the repo's digest only (test-time training for "
                         "repos without training items); repos come from --train-split.")
    ap.add_argument("--init-adapter", default="",
                    help="per_repo: start every repo from this shared adapter.pt.")
    ap.add_argument("--targets", nargs="+", default=L.DEFAULT_TARGETS)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-prompt-tokens", type=int, default=DEFAULT_MAX_PROMPT_TOKENS)
    ap.add_argument("--max-ctx-tokens", type=int, default=DEFAULT_MAX_CTX_TOKENS)
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    args.ce_weight = 0.0 if args.objective == "kl" else 1.0
    if args.kl_weight is None:
        args.kl_weight = 0.0 if args.objective == "ce" else 1.0

    torch.manual_seed(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    repos = [l.strip() for l in open(args.repos_file) if l.strip()] if args.repos_file else None

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").cuda()
    if not args.no_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    mods = L.install(model, args.targets, args.rank, args.alpha)
    meta = {"targets": args.targets, "rank": args.rank, "alpha": args.alpha, "args": vars(args)}

    df = load_items(args.task, args.train_split, repos=repos, max_repos=args.max_repos,
                    seed=args.seed)
    print(f"[train] mode={args.mode} objective={args.objective} kl={args.kl_weight} "
          f"digest_lm={args.digest_lm_weight}: {len(df)} items, {df.repo_id.nunique()} repos",
          flush=True)

    if args.mode == "shared":
        if args.max_items and len(df) > args.max_items:
            df = df.sample(n=args.max_items, random_state=args.seed)
        info = train(model, tok, mods, make_examples(tok, df, args), args)
        torch.save(L.base_state(mods), out / "adapter.pt")
        write_json(out / "adapter.json", {**meta, "train": info})
        return

    write_json(out / "meta.json", meta)
    init_state = torch.load(args.init_adapter, map_location="cpu") if args.init_adapter else None
    if args.digest_only and args.digest_lm_weight <= 0:
        args.digest_lm_weight = 1.0
    for k, (repo, g) in enumerate(df.groupby("repo_id", sort=True)):
        f = out / f"{slug(repo)}.pt"
        if f.exists():
            continue
        if init_state is not None:
            L.load_base_state(mods, init_state)
        else:
            L.reset_base(mods, seed=args.seed + k)
        ex = [] if args.digest_only else make_examples(tok, g, args)
        if args.digest_lm_weight > 0 or args.digest_only:
            ex += digest_examples(tok, repo)
        info = train(model, tok, mods, ex, args, log_prefix=f"[{repo}] ")
        torch.save(L.base_state(mods), f)
        print(f"[train] {k + 1}: {repo} items={len(g)} examples={len(ex)} {info['seconds']}s",
              flush=True)


if __name__ == "__main__":
    main()
