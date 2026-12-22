#!/usr/bin/env python3
"""Adapter-swap and adapter-geometry analysis for Code2LoRA-Static.

Swap (``--condition``), evaluated with the exact decoding of
``hypernetwork/hypernetwork_sampled_test.py`` so ``own`` reproduces the
reported numbers:

* ``own``           each repo gets the adapter generated from its own embedding
* ``swap``          each repo gets the adapter of another repo of the same split
                    (fixed derangement: sorted repo i -> repo (i + n//2) mod n)
* ``random``        each repo gets the adapter of a uniformly drawn other repo
                    (``--donor-seed``)
* ``mean_emb``      one adapter generated from the mean repo embedding
* ``train_mean``    one fixed adapter from training repositories only
* ``mean_adapter``  one adapter whose A / B factors are the mean over repos

Geometry (``--geometry-out``): exact Gram matrix of the per-repo weight
updates dW_t = B_t A_t (summed over module types t) for all repos of the
given splits, from which we report uncentred / centred cosine statistics and
the PCA spectrum of the centred updates. dW is never materialised:
<dW_i, dW_j> = sum((B_i^T B_j) * (A_i A_j^T)).
"""

import argparse
import json
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "hypernetwork"))

from evaluation.data_utils import load_split_with_embeddings  # noqa: E402
from evaluation.metrics import (  # noqa: E402
    postprocess_prediction, strip_comments,
    exact_match, edit_similarity, code_bleu_score,
)


def load_hypernet(ckpt, model, device):
    import hypernetwork_sampled as _hn
    cfg = ckpt["hypernet_config"]
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "gate_proj", "down_proj"]
    specs = _hn.get_module_specs(model, target_modules)
    _hn.replace_with_lora(model, specs, r=cfg.get("lora_rank", 16), alpha=cfg.get("alpha", 32))
    hypernet = _hn.Hypernetwork(
        input_dim=cfg["input_dim"], module_specs=ckpt["module_specs"],
        hidden_dim=cfg.get("hidden_dim", 512), rank=cfg["rank"],
        per_layer=cfg.get("per_layer", False),
        base_rank=cfg.get("base_rank", 0),
        ctx_standardize=cfg.get("ctx_standardize", False),
        constant_ctx=cfg.get("constant_ctx", False),
    )
    hypernet.load_state_dict(ckpt["hypernet_state_dict"])
    hypernet.to(device).eval()
    return hypernet, specs, _hn


@torch.no_grad()
def gen_adapter(hypernet, emb, device):
    ctx = torch.tensor(emb, dtype=torch.float32, device=device).unsqueeze(0)
    ctx = F.normalize(ctx, p=2, dim=-1)
    return hypernet(ctx)


def repo_embeddings(items):
    embs = {}
    for it in items:
        embs.setdefault(it["repo"], it["embedding"])
    return embs


@torch.no_grad()
def geometry(hypernet, embs, device):
    repos = sorted(embs)
    outs = [gen_adapter(hypernet, embs[r], device) for r in repos]
    res = adapter_gram_stats(outs, device)
    k = getattr(hypernet, "base_rank", 0)
    if k:
        gen = [{"A": {t: a[..., k:, :] for t, a in o["A"].items()},
                "B": {t: b[..., k:] for t, b in o["B"].items()}} for o in outs]
        res["generated_only"] = adapter_gram_stats(gen, device)
    return res


@torch.no_grad()
def adapter_gram_stats(outs, device, return_gram=False):
    """Exact dW = B A geometry for a list of head outputs ({"A"/"B": {type: [1, ...]}})."""
    types = sorted(outs[0]["A"].keys())
    n = len(outs)
    G = torch.zeros(n, n, dtype=torch.float64, device=device)
    per_type = {}
    for t in types:
        A_all = torch.stack([o["A"][t][0].float() for o in outs])  # [n, (L,) r, in]
        B_all = torch.stack([o["B"][t][0].float() for o in outs])  # [n, (L,) out, r]
        if A_all.dim() == 3:
            A_all, B_all = A_all.unsqueeze(1), B_all.unsqueeze(1)
        Gt = torch.zeros(n, n, dtype=torch.float64, device=device)
        for li in range(A_all.shape[1]):
            A, B = A_all[:, li], B_all[:, li]
            AA = torch.einsum("ikd,jld->ijkl", A, A)            # A_i A_j^T
            BB = torch.einsum("iok,jol->ijkl", B, B)            # B_i^T B_j
            Gt += (AA * BB).sum(dim=(-1, -2)).double()
            del AA, BB
        per_type[t] = Gt
        G += Gt

    def stats(Gm):
        d = Gm.diag().clamp_min(1e-30).sqrt()
        cos = Gm / d[:, None] / d[None, :]
        off = ~torch.eye(n, dtype=torch.bool, device=Gm.device)
        H = torch.eye(n, dtype=Gm.dtype, device=Gm.device) - 1.0 / n
        Gc = H @ Gm @ H
        dc = Gc.diag().clamp_min(1e-30).sqrt()
        cosc = Gc / dc[:, None] / dc[None, :]
        ev = torch.linalg.eigvalsh(Gc).flip(0).clamp_min(0)
        evr = (ev / ev.sum()).tolist()
        mean_norm2 = Gm.diag().mean().item()
        centred_norm2 = Gc.diag().mean().item()
        return {
            "uncentred_cos_mean": cos[off].mean().item(),
            "uncentred_cos_min": cos[off].min().item(),
            "centred_cos_mean": cosc[off].mean().item(),
            "centred_abs_cos_mean": cosc[off].abs().mean().item(),
            "frac_norm2_in_mean_update": 1.0 - centred_norm2 / mean_norm2,
            "pca_explained_variance_ratio_top10": evr[:10],
            "pca_cumulative_top": {k: float(sum(evr[:k])) for k in (1, 2, 3, 5, 10, 20)},
        }

    res = {
        "n_adapters": n,
        "all_modules": stats(G),
        "per_module_type": {t: stats(Gt) for t, Gt in per_type.items()},
    }
    if return_gram:
        res["gram"] = G
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--splits-dir", required=True, type=Path)
    ap.add_argument("--split", default="cr_test")
    ap.add_argument("--condition",
                    choices=["own", "swap", "random", "mean_emb", "train_mean", "mean_adapter", "none"],
                    default="own")
    ap.add_argument("--donor-seed", type=int, default=0,
                    help="random: seed for drawing each repo's donor (uniform over other repos)")
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--geometry-out", type=Path, default=None)
    ap.add_argument("--geometry-splits", nargs="+", default=["cr_test", "ir_test"])
    ap.add_argument("--model-name", default=None)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--max-input-tokens", type=int, default=16384)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = args.device
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = ckpt["hypernet_config"]
    if args.model_name is None:
        args.model_name = cfg.get("base_model", "Qwen/Qwen2.5-Coder-1.5B")
    target_marker = cfg.get("target_marker", "")
    tok = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, trust_remote_code=True, torch_dtype=torch.bfloat16,
        device_map={"": device},
    )
    model.eval()
    model.config.use_cache = True
    hypernet, specs, _hn = load_hypernet(ckpt, model, device)

    if args.geometry_out is not None:
        embs = {}
        for sp in args.geometry_splits:
            embs.update(repo_embeddings(load_split_with_embeddings(args.splits_dir, sp)))
        geo = geometry(hypernet, embs, device)
        geo["splits"] = args.geometry_splits
        geo["checkpoint"] = str(args.checkpoint)
        args.geometry_out.parent.mkdir(parents=True, exist_ok=True)
        args.geometry_out.write_text(json.dumps(geo, indent=2))
        print(json.dumps(geo["all_modules"], indent=2), flush=True)

    if args.condition == "none" or args.output is None:
        return

    items = load_split_with_embeddings(args.splits_dir, args.split)
    embs = repo_embeddings(items)
    repos = sorted(embs)
    n = len(repos)
    if args.condition == "own":
        adapters = {r: gen_adapter(hypernet, embs[r], device) for r in repos}
        source = {r: r for r in repos}
    elif args.condition == "swap":
        source = {r: repos[(i + n // 2) % n] for i, r in enumerate(repos)}
        adapters = {r: gen_adapter(hypernet, embs[source[r]], device) for r in repos}
    elif args.condition == "random":
        rng = random.Random(args.donor_seed)
        source = {r: rng.choice([d for d in repos if d != r]) for r in repos}
        adapters = {r: gen_adapter(hypernet, embs[source[r]], device) for r in repos}
    elif args.condition in ("mean_emb", "train_mean"):
        pool = (repo_embeddings(load_split_with_embeddings(args.splits_dir, "train"))
                if args.condition == "train_mean" else embs)
        print(f"{args.condition}: averaging {len(pool)} repositories", flush=True)
        e = torch.stack([F.normalize(torch.tensor(pool[r], dtype=torch.float32), dim=-1)
                         for r in sorted(pool)]).mean(0)
        a = gen_adapter(hypernet, e.tolist(), device)
        adapters = {r: a for r in repos}
        source = {r: f"<{args.condition}>" for r in repos}
    else:
        outs = [gen_adapter(hypernet, embs[r], device) for r in repos]
        a = {k: {t: torch.stack([o[k][t] for o in outs]).mean(0) for t in outs[0][k]}
             for k in ("A", "B")}
        adapters = {r: a for r in repos}
        source = {r: "<mean_adapter>" for r in repos}

    bos_id = _hn.get_bos_id(tok)
    em_count, bleu_sum, edit_sum = 0, 0.0, 0.0
    entries = []
    current = None
    for i, it in enumerate(items):
        if it["repo"] != current:
            _hn.inject_lora_weights(model, specs, adapters[it["repo"]], batch_index=0)
            current = it["repo"]
        ids = [bos_id] + tok.encode(it["prefix"] + target_marker, add_special_tokens=False)
        if len(ids) > args.max_input_tokens:
            ids = ids[-args.max_input_tokens:]
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.no_grad():
            out = model.generate(inp, max_new_tokens=args.max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        pred = tok.decode(out[0][len(ids):].tolist(), skip_special_tokens=True)
        pred_clean = postprocess_prediction(pred, it["target"])
        target_clean = strip_comments(it["target"])
        em = exact_match(pred_clean, target_clean)
        bleu = code_bleu_score(pred_clean, target_clean)
        es = edit_similarity(pred_clean, target_clean)
        em_count += int(bool(em)); bleu_sum += bleu; edit_sum += es
        entries.append({"repo": it["repo"], "adapter_from": source[it["repo"]],
                        "expected": target_clean, "got": pred_clean,
                        "exact_match": em, "code_bleu": bleu, "edit_similarity": es})
        if (i + 1) % 200 == 0 or i + 1 == len(items):
            k = len(entries)
            res = {"condition": args.condition, "split": args.split,
                   "checkpoint": str(args.checkpoint),
                   "exact_match_pct": 100.0 * em_count / k, "n": k, "n_total": len(items),
                   "code_bleu": bleu_sum / k, "edit_similarity": edit_sum / k,
                   "entries": entries}
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(res, indent=2))
            print(f"  {k}/{len(items)}  EM={res['exact_match_pct']:.2f}", flush=True)


if __name__ == "__main__":
    main()
