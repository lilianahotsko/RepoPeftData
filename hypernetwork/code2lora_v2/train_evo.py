#!/usr/bin/env python3
"""Train Code2LoRA-Evo v2: repository memory of file slots plus a change-log.

* **Memory.** Per-file slots come from the frozen backbone's hidden states over each
  file's API digest (per-file Perceiver, as in Static v2 ``--repr tokens``). Digests are
  versioned by blob SHA and each file is encoded independently, so the memory at commit
  t is updated by re-encoding only the files whose blob changed (``EvoInputs`` keeps a
  per-blob cache); the result equals a full re-encode at t.
* **Change-log.** The API diffs (definition / import / module-assignment lines) of the
  last ``--changelog`` commits up to t are encoded the same way and compressed by a
  second Perceiver into extra slots, tagged with a learned type embedding.

Training mixes T2 items (conditioned on their commit) with T1 items (HEAD, empty
change-log). Validation reports own / stale (anchor snapshot) / base-only CE on T2.

    python hypernetwork/code2lora_v2/train_evo.py --init $V2/static/tokens_ce_kl/best.pt \
        --out-dir $V2/evo/evo_v2
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pyarrow.dataset as pads
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from code2lora_v2 import lora as L  # noqa: E402
from code2lora_v2.data import collate_lm, load_items, prompt_ids, target_ids, write_json  # noqa: E402
from code2lora_v2.encoder import FilePerceiver, LoRAHyperNet, RepoEncoder  # noqa: E402
from code2lora_v2.repo_inputs import digest_states, select_files  # noqa: E402
from code2lora_v2.data import repo_digests  # noqa: E402
from code2lora_v2.train_static import (build_model, encode_slots, microbatches,  # noqa: E402
                                       per_item_ce, set_adapters, target_logits_teacher)

COMMITS_DIR = Path("/scratch/lhotsko/REPO_DATASET/commit_parquet_hf_v2/commits")
_DEF = re.compile(r"\s*(async\s+def|def|class)\s|(import|from)\s|[A-Za-z_]\w*\s*(:[^=]+)?=[^=]")


def api_diff(diff: str, max_chars: int = 1200) -> str:
    out = []
    for ln in (diff or "").splitlines():
        if ln.startswith("+++ b/"):
            out.append("# file: " + ln[6:])
        elif ln[:1] in "+-" and not ln.startswith(("+++", "---")) and _DEF.match(ln[1:]):
            out.append(ln[0] + ln[1:].rstrip()[:200])
    return "\n".join(out)[:max_chars]


class CommitLog:
    """(repo, sha) -> API diffs of the last K commits (oldest first), from the v2 parquets."""

    def __init__(self, k: int):
        self.k = k
        self._repo: Dict[str, Tuple[Dict[str, int], List[str]]] = {}

    def _load(self, repo: str):
        if repo in self._repo:
            return self._repo[repo]
        rows = []
        for f in sorted(COMMITS_DIR.glob("*.parquet")):
            t = pads.dataset(str(f)).to_table(
                columns=["commit_index", "commit_sha", "production_code_diff"],
                filter=pads.field("repo_id") == repo)
            rows += list(zip(t["commit_index"].to_pylist(), t["commit_sha"].to_pylist(),
                             t["production_code_diff"].to_pylist()))
        rows.sort()
        idx = {s: i for i, (_ci, s, _d) in enumerate(rows)}
        diffs = [api_diff(d) for _ci, _s, d in rows]
        if len(self._repo) > 64:
            self._repo.pop(next(iter(self._repo)))
        self._repo[repo] = (idx, diffs)
        return self._repo[repo]

    def texts(self, repo: str, sha: Optional[str]) -> List[str]:
        if sha is None or self.k <= 0:
            return []
        idx, diffs = self._load(repo)
        if sha not in idx:
            return []
        i = idx[sha]
        return [d for d in diffs[max(0, i - self.k + 1): i + 1] if d]


class EvoInputs:
    """Token-state inputs with a per-blob cache (incremental memory) and the change-log."""

    def __init__(self, model, tok, max_files=256, file_tokens=384, state_layer=16,
                 changelog: int = 8, diff_tokens: int = 384, cache_repos: int = 4):
        self.model, self.tok = model, tok
        self.max_files, self.file_tokens, self.state_layer = max_files, file_tokens, state_layer
        self.log = CommitLog(changelog)
        self.diff_tokens = diff_tokens
        self.cache: "OrderedDict[str, Dict[str, torch.Tensor]]" = OrderedDict()
        self.cache_repos = cache_repos
        self.encoded_files = 0
        self.requested_files = 0

    def _states(self, rows):
        mods = getattr(self.model, "_v2_mods", None)
        if mods is not None:
            with L.disabled(mods):
                return digest_states(self.model, self.tok, rows, self.file_tokens, self.state_layer)
        return digest_states(self.model, self.tok, rows, self.file_tokens, self.state_layer)

    @torch.no_grad()
    def get(self, repo: str, commit: Optional[str], use_cache: bool = True,
            changelog: bool = True) -> Dict[str, torch.Tensor]:
        rows = select_files(repo_digests(repo, commit), self.max_files)
        if repo not in self.cache:
            self.cache[repo] = {}
            while len(self.cache) > self.cache_repos:
                self.cache.popitem(last=False)
        self.cache.move_to_end(repo)
        blob_cache = self.cache[repo] if use_cache else {}
        missing = [r for r in rows if r[1] not in blob_cache]
        self.requested_files += len(rows)
        self.encoded_files += len(missing)
        if missing:
            st = self._states(missing)
            for k, r in enumerate(missing):
                n = int((~st["pad"][k]).sum())
                blob_cache[r[1]] = st["states"][k, :n].clone()
        seqs = [blob_cache[r[1]] for r in rows] if rows else []
        out = {}
        if seqs:
            T = max(s.size(0) for s in seqs)
            H = seqs[0].size(1)
            states = torch.zeros(len(seqs), T, H, dtype=seqs[0].dtype, device=seqs[0].device)
            pad = torch.ones(len(seqs), T, dtype=torch.bool, device=seqs[0].device)
            for i, s in enumerate(seqs):
                states[i, :s.size(0)] = s
                pad[i, :s.size(0)] = False
            out.update(states=states, pad=pad)
        texts = self.log.texts(repo, commit) if changelog else []
        if texts:
            st = digest_states_text(self, texts)
            out.update(diff_states=st["states"], diff_pad=st["pad"])
        return out


def digest_states_text(ei: EvoInputs, texts: List[str]):
    rows = [("", "", t) for t in texts]
    mods = getattr(ei.model, "_v2_mods", None)
    with L.disabled(mods):
        return digest_states(ei.model, ei.tok, rows, ei.diff_tokens, ei.state_layer)


class EvoEncoder(nn.Module):
    """File-slot memory (per-file Perceiver) + change-log slots (per-diff Perceiver)."""

    def __init__(self, d: int, hidden: int, m_file: int = 4, m_diff: int = 4):
        super().__init__()
        self.d = d
        self.files = RepoEncoder("tokens", d, backbone_hidden=hidden, m_file=m_file)
        self.diffs = FilePerceiver(hidden, d, m_diff)
        self.kind = nn.Parameter(torch.zeros(2, d))
        self.empty = nn.Parameter(torch.zeros(1, d))

    def forward(self, x):
        parts = []
        if "states" in x:
            parts.append(self.files(x)[0] + self.kind[0])
        if "diff_states" in x:
            lat = self.diffs(x["diff_states"].float(), x["diff_pad"])
            parts.append(lat.reshape(-1, self.d) + self.kind[1])
        if not parts:
            parts.append(self.empty)
        return torch.cat(parts, 0), None


def build_evo(args):
    args.repr = "tokens"
    tok, model, mods, specs, hyper = build_model(args)
    hyper.enc = EvoEncoder(args.d, model.config.hidden_size, args.m_file, args.m_diff).cuda()
    return tok, model, mods, specs, hyper


def prepare(tok, df, args, with_teacher: bool, use_commit: bool):
    by: Dict[Tuple, List[dict]] = {}
    for r in df.itertuples():
        key = (r.repo_id, r.commit_sha if use_commit else None,
               getattr(r, "anchor_sha", None) if use_commit else None)
        by.setdefault(key, []).append({
            "student": prompt_ids(tok, r.path, r.prefix, None, args.max_prompt_tokens),
            "teacher": (prompt_ids(tok, r.path, r.prefix, getattr(r, args.oracle_field),
                                   args.max_prompt_tokens, args.max_ctx_tokens)
                        if with_teacher else None),
            "target": target_ids(tok, r.target)})
    return by


@torch.no_grad()
def validate(model, mods, specs, hyper, ein, val, pad_id) -> Dict:
    hyper.eval()
    res = {"own": [], "stale": [], "base": []}
    for (repo, commit, anchor), ex in sorted(val.items()):
        batch = {k: v.cuda() for k, v in collate_lm([e["student"] for e in ex],
                                                    [e["target"] for e in ex], pad_id).items()}
        idx = torch.zeros(len(ex), dtype=torch.long, device="cuda")
        for mode, c in (("own", commit), ("stale", anchor)):
            slots, pm = encode_slots(hyper, [ein.get(repo, c)])
            set_adapters(mods, specs, hyper(slots, pm), idx)
            res[mode] += per_item_ce(model, batch)[0].tolist()
        L.clear_generated(mods)
        res["base"] += per_item_ce(model, batch)[0].tolist()
    hyper.train()
    out = {k: float(sum(v) / max(len(v), 1)) for k, v in res.items()}
    out["stale_minus_own"] = out["stale"] - out["own"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", default="", help="Static v2 checkpoint (tokens repr) to start from.")
    ap.add_argument("--objective", choices=["ce", "ce_kl"], default="ce_kl")
    ap.add_argument("--oracle-field", default="oracle_context",
                    help="Task column used as the teacher's prompt context.")
    ap.add_argument("--kl-weight", type=float, default=1.0)
    ap.add_argument("--changelog", type=int, default=8)
    ap.add_argument("--m-diff", type=int, default=4)
    ap.add_argument("--t1-frac", type=float, default=0.3)
    ap.add_argument("--repos-file", default="")
    ap.add_argument("--max-repos", type=int, default=0)
    ap.add_argument("--val-keys", type=int, default=48)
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
    ap.add_argument("--keys-per-step", type=int, default=2)
    ap.add_argument("--items-per-key", type=int, default=8)
    ap.add_argument("--steps-per-group", type=int, default=2)
    ap.add_argument("--mb-tokens", type=int, default=12288)
    ap.add_argument("--max-steps", type=int, default=6000)
    ap.add_argument("--lr-hyper", type=float, default=1e-4)
    ap.add_argument("--lr-base", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--diverge-ce", type=float, default=6.0,
                    help="Exit with code 3 if the logged CE exceeds this 3 times in a row.")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--max-prompt-tokens", type=int, default=4096)
    ap.add_argument("--max-ctx-tokens", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    if args.objective == "ce":
        args.kl_weight = 0.0
    args.evo = True

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tok, model, mods, specs, hyper = build_evo(args)
    if args.init:
        ck = torch.load(args.init, map_location="cpu", weights_only=False)
        state = {k.replace("enc.", "enc.files.", 1) if k.startswith("enc.") else k: v
                 for k, v in ck["hyper"].items()}
        missing, unexpected = hyper.load_state_dict(state, strict=False)
        L.load_base_state(mods, ck["base"])
        print(f"[evo] init from {args.init}: missing={len(missing)} unexpected={len(unexpected)}",
              flush=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ein = EvoInputs(model, tok, args.max_files, args.file_tokens, args.state_layer, args.changelog)

    repos = [l.strip() for l in open(args.repos_file) if l.strip()] if args.repos_file else None
    t2 = prepare(tok, load_items("t2", "train", repos=repos, max_repos=args.max_repos,
                                 seed=args.seed), args, args.kl_weight > 0, True)
    t1 = prepare(tok, load_items("t1", "train", repos=sorted({k[0] for k in t2}), seed=args.seed),
                 args, args.kl_weight > 0, False)
    vdf = load_items("t2", "ir_val", repos=sorted({k[0] for k in t2}), clean=True, seed=1)
    val = prepare(tok, vdf, args, False, True)
    vkeys = sorted(val)
    random.Random(1).shuffle(vkeys)
    val = {k: val[k][:6] for k in vkeys[: args.val_keys]}
    print(f"[evo] t2 keys={len(t2)} items={sum(map(len, t2.values()))}; t1 repos={len(t1)}; "
          f"val keys={len(val)}", flush=True)

    opt = torch.optim.AdamW([
        {"params": list(hyper.parameters()), "lr": args.lr_hyper, "weight_decay": 0.01},
        {"params": list(L.base_parameters(mods)), "lr": args.lr_base, "weight_decay": 0.0}])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup) *
                                              0.5 * (1 + math.cos(math.pi * min(s, args.max_steps)
                                                                  / args.max_steps)))
    trainable = list(hyper.parameters()) + list(L.base_parameters(mods))
    k2, k1 = sorted(t2), sorted(t1)
    model.train()
    hyper.train()
    best, step, t0, hist = float("inf"), 0, time.time(), []
    n_bad = 0
    while step < args.max_steps:
        pool, keys = (t1, k1) if random.random() < args.t1_frac else (t2, k2)
        group = random.sample(keys, args.keys_per_step)
        inputs = [ein.get(k[0], k[1]) for k in group]
        for _ in range(args.steps_per_group):
            ex, src = [], []
            for gi, k in enumerate(group):
                pick = random.sample(pool[k], min(args.items_per_key, len(pool[k])))
                ex += pick
                src += [gi] * len(pick)
            slots, pmask = encode_slots(hyper, inputs)
            gen = hyper(slots, pmask)
            n_items, n_tok = len(ex), sum(len(e["target"]) for e in ex)
            opt.zero_grad(set_to_none=True)
            mbs = microbatches([len(e["student"]) + len(e["target"]) for e in ex], args.mb_tokens)
            acc = {"ce": 0.0, "kl": 0.0}
            for mi, idx in enumerate(mbs):
                sub = [ex[i] for i in idx]
                batch = {k: v.cuda() for k, v in collate_lm([e["student"] for e in sub],
                                                            [e["target"] for e in sub],
                                                            pad_id).items()}
                set_adapters(mods, specs, gen, torch.tensor([src[i] for i in idx], device="cuda"))
                ce_items, s_logits, _ = per_item_ce(model, batch)
                loss = ce_items.sum() / n_items
                acc["ce"] += loss.item()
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
                loss.backward(retain_graph=mi < len(mbs) - 1)
                L.clear_generated(mods)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % args.log_every == 0:
                print(json.dumps({**{k: round(v, 4) for k, v in acc.items()}, "step": step,
                                  "enc_frac": round(ein.encoded_files / max(ein.requested_files, 1), 3),
                                  "sec": round(time.time() - t0, 1)}), flush=True)
                n_bad = n_bad + 1 if acc["ce"] > args.diverge_ce else 0
                if n_bad >= 3:
                    print(f"[diverged] ce > {args.diverge_ce} for 3 log intervals", flush=True)
                    sys.exit(3)
            if step % args.eval_every == 0 or step == args.max_steps:
                v = {"t2_ir_val": validate(model, mods, specs, hyper, ein, val, pad_id), "step": step}
                hist.append(v)
                print("[val] " + json.dumps(v), flush=True)
                ckpt = {"hyper": hyper.state_dict(), "base": L.base_state(mods), "args": vars(args),
                        "step": step, "val": v}
                torch.save(ckpt, out / "last.pt")
                if v["t2_ir_val"]["own"] < best:
                    best = v["t2_ir_val"]["own"]
                    torch.save(ckpt, out / "best.pt")
                write_json(out / "val_history.json", hist)
            if step >= args.max_steps:
                break


if __name__ == "__main__":
    main()
