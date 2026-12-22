#!/usr/bin/env python3
"""Train Code2LoRA-Static v2 on cross-file completion (T1).

Adapter for an item of repository r:  base LoRA (learned, shared) + G(encode(r)).

Loss per item (target tokens only):
    CE(target | prefix; adapter_r)
  + kl_weight   * KL(teacher with oracle context || student)
  + swap_weight * max(0, margin + CE_own - CE_swap)      (adapter of another repo)

Steps are grouped: ``repos_per_step`` repositories are encoded once (frozen backbone,
no grad) and reused for ``steps_per_group`` consecutive steps with fresh items.
Validation (teacher-forced CE on a fixed item sample) reports own / swap / base-only
adapters, so the conditioning gap is visible during training.

    python hypernetwork/code2lora_v2/train_static.py --repr tokens --objective ce_kl \
        --repos-file $V2/g2/repos100.txt --out-dir $V2/g2/tokens_ce_kl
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
from code2lora_core import get_module_specs  # noqa: E402
from code2lora_v2 import lora as L  # noqa: E402
from code2lora_v2.data import (DEFAULT_MAX_CTX_TOKENS, DEFAULT_MAX_PROMPT_TOKENS,  # noqa: E402
                               collate_lm, load_items, prompt_ids, target_ids, write_json)
from code2lora_v2.encoder import LoRAHyperNet, RepoEncoder, expand_to_modules  # noqa: E402
from code2lora_v2.repo_inputs import RepoInputs  # noqa: E402

MODEL = "Qwen/Qwen2.5-Coder-1.5B"


def build_model(args):
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").cuda()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    specs = get_module_specs(model, args.targets)
    mods = L.install(model, args.targets, args.rank_base, args.alpha_base,
                     args.rank_gen, args.alpha_gen)
    model._v2_mods = mods
    gen_specs = [s for s in specs if s.type in args.gen_targets]
    type_dims = {s.type: (s.in_features, s.out_features) for s in gen_specs}
    n_layers = model.config.num_hidden_layers
    std = getattr(args, "standardize", False)
    enc = RepoEncoder(args.repr, args.d, backbone_hidden=model.config.hidden_size,
                      m_file=args.m_file, standardize=std)
    hyper = LoRAHyperNet(type_dims, n_layers, args.rank_gen, args.d, args.depth, enc,
                         standardize=std).cuda()
    return tok, model, mods, gen_specs, hyper


def encode_slots(hyper, inputs: List[Dict[str, torch.Tensor]]):
    """Encode R repos -> padded slots [R, S, d] and pad mask [R, S]."""
    outs = [hyper.enc(x)[0] for x in inputs]
    S = max(o.size(0) for o in outs)
    slots = torch.zeros(len(outs), S, hyper.d, device=outs[0].device)
    pad = torch.ones(len(outs), S, dtype=torch.bool, device=outs[0].device)
    for i, o in enumerate(outs):
        slots[i, :o.size(0)] = o
        pad[i, :o.size(0)] = False
    return slots, pad


def per_item_ce(model, batch) -> torch.Tensor:
    """Mean target-token CE per row [B]."""
    h = model.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
                    ).last_hidden_state
    lab = batch["labels"][:, 1:]
    pos = (lab != -100).nonzero(as_tuple=False)
    logits = model.lm_head(h[pos[:, 0], pos[:, 1]]).float()
    tok_ce = F.cross_entropy(logits, lab[pos[:, 0], pos[:, 1]], reduction="none")
    B = lab.size(0)
    sums = torch.zeros(B, device=tok_ce.device).index_add_(0, pos[:, 0], tok_ce)
    cnt = torch.zeros(B, device=tok_ce.device).index_add_(0, pos[:, 0], torch.ones_like(tok_ce))
    return sums / cnt.clamp(min=1), logits, pos


def target_logits_teacher(model, batch):
    h = model.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
                    ).last_hidden_state
    lab = batch["labels"][:, 1:]
    pos = (lab != -100).nonzero(as_tuple=False)
    return model.lm_head(h[pos[:, 0], pos[:, 1]]).float()


def prepare(tok, df, args, with_teacher: bool) -> Dict[str, List[dict]]:
    by_repo: Dict[str, List[dict]] = {}
    for r in df.itertuples():
        by_repo.setdefault(r.repo_id, []).append({
            "student": prompt_ids(tok, r.path, r.prefix, None, args.max_prompt_tokens),
            "teacher": (prompt_ids(tok, r.path, r.prefix, getattr(r, args.oracle_field),
                                   args.max_prompt_tokens, args.max_ctx_tokens)
                        if with_teacher else None),
            "target": target_ids(tok, r.target)})
    return by_repo


def microbatches(lengths: List[int], budget: int) -> List[List[int]]:
    """Group indices (sorted by length) so that rows * max_len <= budget per group."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    out, cur, cur_max = [], [], 0
    for i in order:
        new_max = max(cur_max, lengths[i])
        if cur and new_max * (len(cur) + 1) > budget:
            out.append(cur)
            cur, new_max = [], lengths[i]
        cur.append(i)
        cur_max = new_max
    if cur:
        out.append(cur)
    return out


def set_adapters(mods, specs, gen, sample_repo):
    A, B = expand_to_modules(gen, specs, sample_repo)
    L.set_generated(mods, A, B)


@torch.no_grad()
def validate(model, tok, mods, specs, hyper, rin, val: Dict[str, List[dict]], pad_id) -> Dict:
    hyper.eval()
    repos = sorted(val)
    res = {"own": [], "swap": [], "base": []}
    for i, repo in enumerate(repos):
        other = repos[(i + 1) % len(repos)]
        slots, pmask = encode_slots(hyper, [rin.get(repo), rin.get(other)])
        gen = hyper(slots, pmask)
        ex = val[repo]
        batch = {k: v.cuda() for k, v in collate_lm([e["student"] for e in ex],
                                                    [e["target"] for e in ex], pad_id).items()}
        idx = torch.zeros(len(ex), dtype=torch.long, device="cuda")
        for mode, src in (("own", idx), ("swap", idx + 1)):
            set_adapters(mods, specs, gen, src)
            ce, _, _ = per_item_ce(model, batch)
            res[mode] += ce.tolist()
        L.clear_generated(mods)
        ce, _, _ = per_item_ce(model, batch)
        res["base"] += ce.tolist()
    hyper.train()
    out = {k: float(sum(v) / max(len(v), 1)) for k, v in res.items()}
    out["swap_minus_own"] = out["swap"] - out["own"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repr", choices=["pooled", "files", "tokens", "constant"], required=True)
    ap.add_argument("--objective", choices=["ce", "ce_kl"], default="ce_kl")
    ap.add_argument("--oracle-field", default="oracle_context",
                    help="Task column used as the teacher's prompt context.")
    ap.add_argument("--kl-weight", type=float, default=1.0)
    ap.add_argument("--swap-weight", type=float, default=0.0)
    ap.add_argument("--standardize", action="store_true",
                    help="z-score encoder inputs (training-repo stats) and the hypernet's "
                         "query outputs across repos; bias-free heads.")
    ap.add_argument("--margin", type=float, default=0.5)
    ap.add_argument("--task", default="t1")
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--repos-file", default="")
    ap.add_argument("--max-repos", type=int, default=0)
    ap.add_argument("--val-repos", type=int, default=24)
    ap.add_argument("--val-per-repo", type=int, default=8)
    ap.add_argument("--targets", nargs="+", default=L.DEFAULT_TARGETS)
    ap.add_argument("--gen-targets", nargs="+", default=L.DEFAULT_TARGETS)
    ap.add_argument("--rank-base", type=int, default=16)
    ap.add_argument("--alpha-base", type=float, default=32.0)
    ap.add_argument("--rank-gen", type=int, default=8)
    ap.add_argument("--alpha-gen", type=float, default=16.0)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--m-file", type=int, default=4)
    ap.add_argument("--max-files", type=int, default=256)
    ap.add_argument("--file-tokens", type=int, default=384)
    ap.add_argument("--state-layer", type=int, default=16)
    ap.add_argument("--repos-per-step", type=int, default=2)
    ap.add_argument("--items-per-repo", type=int, default=8)
    ap.add_argument("--steps-per-group", type=int, default=4)
    ap.add_argument("--mb-tokens", type=int, default=12288,
                    help="Padded-token budget per student micro-batch.")
    ap.add_argument("--max-steps", type=int, default=6000)
    ap.add_argument("--lr-hyper", type=float, default=1e-4)
    ap.add_argument("--lr-base", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--diverge-ce", type=float, default=6.0,
                    help="Exit with code 3 if the logged CE exceeds this 3 times in a row.")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--max-prompt-tokens", type=int, default=DEFAULT_MAX_PROMPT_TOKENS)
    ap.add_argument("--max-ctx-tokens", type=int, default=DEFAULT_MAX_CTX_TOKENS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    if args.objective == "ce":
        args.kl_weight = 0.0

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tok, model, mods, specs, hyper = build_model(args)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    rin = RepoInputs(args.repr, model, tok, args.max_files, args.file_tokens, args.state_layer)

    repos = [l.strip() for l in open(args.repos_file) if l.strip()] if args.repos_file else None
    df = load_items(args.task, args.train_split, repos=repos, max_repos=args.max_repos,
                    seed=args.seed)
    train = prepare(tok, df, args, with_teacher=args.kl_weight > 0)
    val_df = load_items(args.task, "ir_val", repos=sorted(train), per_repo=args.val_per_repo,
                        clean=True, seed=1, max_repos=args.val_repos)
    cr_df = load_items(args.task, "cr_val", per_repo=args.val_per_repo, seed=1,
                       max_repos=args.val_repos)
    val_ir = prepare(tok, val_df, args, with_teacher=False)
    val_cr = prepare(tok, cr_df, args, with_teacher=False)
    n_hyper = sum(p.numel() for p in hyper.parameters())
    print(f"[c2l2] repr={args.repr} obj={args.objective} swap={args.swap_weight}: "
          f"{sum(map(len, train.values()))} items / {len(train)} repos; hyper {n_hyper / 1e6:.1f}M",
          flush=True)

    opt = torch.optim.AdamW([
        {"params": list(hyper.parameters()), "lr": args.lr_hyper, "weight_decay": 0.01},
        {"params": list(L.base_parameters(mods)), "lr": args.lr_base, "weight_decay": 0.0}])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup) *
                                              0.5 * (1 + math.cos(math.pi * min(s, args.max_steps)
                                                                  / args.max_steps)))
    repo_list = sorted(train)
    weights = [math.sqrt(len(train[r])) for r in repo_list]
    if args.standardize:
        fit = random.Random(args.seed).sample(repo_list, min(24, len(repo_list)))
        hyper.enc.fit_input_stats([rin.get(r) for r in fit])
    model.train()
    hyper.train()
    best, step, t0, hist = float("inf"), 0, time.time(), []
    n_bad = 0
    trainable = list(hyper.parameters()) + list(L.base_parameters(mods))
    while step < args.max_steps:
        group = random.choices(repo_list, weights=weights, k=args.repos_per_step)
        while len(set(group)) < len(group):
            group = random.choices(repo_list, weights=weights, k=args.repos_per_step)
        inputs = [rin.get(r) for r in group]
        for _ in range(args.steps_per_group):
            ex, src = [], []
            for gi, r in enumerate(group):
                pick = random.sample(train[r], min(args.items_per_repo, len(train[r])))
                ex += pick
                src += [gi] * len(pick)
            slots, pmask = encode_slots(hyper, inputs)
            gen = hyper(slots, pmask)
            n_items = len(ex)
            n_tok = sum(len(e["target"]) for e in ex)
            opt.zero_grad(set_to_none=True)
            mbs = microbatches([len(e["student"]) + len(e["target"]) for e in ex],
                               args.mb_tokens // (2 if args.swap_weight > 0 else 1))
            acc = {"ce": 0.0, "kl": 0.0, "hinge": 0.0, "swap_gap": 0.0}
            for mi, idx in enumerate(mbs):
                sub = [ex[i] for i in idx]
                s_t = torch.tensor([src[i] for i in idx], device="cuda")
                m = len(sub)
                batch = {k: v.cuda() for k, v in collate_lm([e["student"] for e in sub],
                                                            [e["target"] for e in sub],
                                                            pad_id).items()}
                if args.swap_weight > 0:
                    # One forward over [own; swapped] rows: checkpoint recomputation reads
                    # the adapters set on the modules, so they must not change before backward.
                    batch = {k: torch.cat([v, v], 0) for k, v in batch.items()}
                    set_adapters(mods, specs, gen, torch.cat([s_t, (s_t + 1) % len(group)]))
                else:
                    set_adapters(mods, specs, gen, s_t)
                ce_all, s_logits, pos = per_item_ce(model, batch)
                ce_items = ce_all[:m]
                s_logits = s_logits[pos[:, 0] < m]
                loss = ce_items.sum() / n_items
                acc["ce"] += ce_items.sum().item() / n_items
                if args.kl_weight > 0:
                    tb = {k: v.cuda() for k, v in collate_lm([e["teacher"] for e in sub],
                                                             [e["target"] for e in sub],
                                                             pad_id).items()}
                    with torch.no_grad(), L.disabled(mods):
                        t_logits = target_logits_teacher(model, tb)
                    kl = F.kl_div(F.log_softmax(s_logits, -1), F.log_softmax(t_logits, -1),
                                  log_target=True, reduction="sum") / n_tok
                    loss = loss + args.kl_weight * kl
                    acc["kl"] += kl.item()
                if args.swap_weight > 0:
                    ce_swap = ce_all[m:]
                    hinge = F.relu(args.margin + ce_items - ce_swap).sum() / n_items
                    loss = loss + args.swap_weight * hinge
                    acc["hinge"] += hinge.item()
                    acc["swap_gap"] += (ce_swap - ce_items).sum().item() / n_items
                loss.backward(retain_graph=mi < len(mbs) - 1)
                L.clear_generated(mods)
            logs = {k: round(v, 4) for k, v in acc.items() if v}
            logs["mbs"] = len(mbs)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % args.log_every == 0:
                logs.update(step=step, sec=round(time.time() - t0, 1))
                print(json.dumps(logs), flush=True)
                n_bad = n_bad + 1 if acc["ce"] > args.diverge_ce else 0
                if n_bad >= 3:
                    print(f"[diverged] ce > {args.diverge_ce} for 3 log intervals", flush=True)
                    sys.exit(3)
            if step % args.eval_every == 0 or step == args.max_steps:
                v = {"ir": validate(model, tok, mods, specs, hyper, rin, val_ir, pad_id),
                     "cr": validate(model, tok, mods, specs, hyper, rin, val_cr, pad_id),
                     "step": step}
                hist.append(v)
                print("[val] " + json.dumps(v), flush=True)
                score = v["ir"]["own"] + v["cr"]["own"]
                ckpt = {"hyper": hyper.state_dict(), "base": L.base_state(mods),
                        "args": vars(args), "step": step, "val": v}
                torch.save(ckpt, out / "last.pt")
                if score < best:
                    best = score
                    torch.save(ckpt, out / "best.pt")
                write_json(out / "val_history.json", hist)
            if step >= args.max_steps:
                break


if __name__ == "__main__":
    main()
