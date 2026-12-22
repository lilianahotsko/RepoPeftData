#!/usr/bin/env python3
"""Geometry of Code2LoRA v2 generated adapters across repositories (collapse check).

For N repos: encode the repo, generate the adapter, and form the weight update
dW = s_gen * B @ A for a fixed set of modules. Reports the mean pairwise cosine of the
flattened dW (uncentred and centred), the share of squared norm in the cross-repo mean,
and the same statistics for the mean-pooled encoder slots.

    python analysis/v2/adapter_geometry.py --ckpt $V2/g2/tokens_ce_n1/last.pt --n-repos 20
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "hypernetwork"))
from code2lora_v2.data import load_items  # noqa: E402
from code2lora_v2.repo_inputs import RepoInputs  # noqa: E402
from code2lora_v2.train_static import build_model  # noqa: E402


def stats(X: torch.Tensor) -> dict:
    X = X.float()
    Xn = F.normalize(X, dim=-1)
    n = X.size(0)
    off = ~torch.eye(n, dtype=torch.bool, device=X.device)
    cos = (Xn @ Xn.t())[off].mean().item()
    C = X - X.mean(0, keepdim=True)
    Cn = F.normalize(C, dim=-1)
    ccos = (Cn @ Cn.t())[off].abs().mean().item()
    mean_share = (X.mean(0).pow(2).sum() * n / X.pow(2).sum()).item()
    return {"cos": round(cos, 5), "centred_abs_cos": round(ccos, 4),
            "mean_norm_share": round(mean_share, 5),
            "rel_spread": round((C.norm(dim=-1).mean() / X.mean(0).norm()).item(), 5)}


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="cr_val")
    ap.add_argument("--n-repos", type=int, default=20)
    ap.add_argument("--layers", nargs="+", type=int, default=[0, 13, 27])
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    targs = argparse.Namespace(**ck["args"])
    tok, model, mods, specs, hyper = build_model(targs)
    hyper.load_state_dict(ck["hyper"])
    hyper.eval()
    model.eval()
    rin = RepoInputs(targs.repr, model, tok, targs.max_files, targs.file_tokens,
                     targs.state_layer)
    repos = sorted(load_items("t1", args.split, max_repos=args.n_repos)["repo_id"].unique())
    dws, slot_means = {}, []
    s_gen = next(iter(mods.values())).s_gen
    for r in repos:
        s, _ = hyper.enc(rin.get(r))
        slot_means.append(s.mean(0))
        gen = hyper(s.unsqueeze(0), None)
        for t in hyper.types:
            for l in args.layers:
                A = gen["A"][t][0, l].float()
                B = gen["B"][t][0, l].float()
                dws.setdefault(f"{t}.L{l}", []).append((s_gen * B @ A).flatten())
    res = {"ckpt": args.ckpt, "step": ck.get("step"), "repos": len(repos),
           "slots": stats(torch.stack(slot_means)),
           "dW": {k: stats(torch.stack(v)) for k, v in sorted(dws.items())}}
    allw = torch.stack([torch.cat([dws[k][i] for k in sorted(dws)]) for i in range(len(repos))])
    res["dW_all"] = stats(allw)
    print(json.dumps(res, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
