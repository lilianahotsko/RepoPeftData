"""Repository encoders and the cross-attention LoRA hypernetwork.

Representations (``--repr``), all mapped to a set of slots [S, d]:

* ``pooled``  v1 2048-d repo vector (maxmean over per-blob embeddings) -> 1 slot.
* ``files``   set of per-file 1024-d embeddings (``static_commit/cache``) -> 1 slot per file.
* ``tokens``  frozen-backbone hidden states of each file's API digest; a per-file
              Perceiver compresses every file into ``m_file`` latents.
* ``constant`` a learned constant slot set (no repository input; control).

The hypernetwork has one learned query per (layer, module type). Queries cross-attend
over the slots; a per-type linear head maps each query output to that layer's A and B.
B starts at zero, so training starts from the learned base LoRA alone.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class XAttnBlock(nn.Module):
    def __init__(self, d: int, kv_dim: int, heads: int = 8, ff_mult: int = 2):
        super().__init__()
        self.q_norm = nn.LayerNorm(d)
        self.kv_norm = nn.LayerNorm(kv_dim)
        self.attn = nn.MultiheadAttention(d, heads, kdim=kv_dim, vdim=kv_dim, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, ff_mult * d), nn.GELU(),
                                nn.Linear(ff_mult * d, d))

    def forward(self, q, kv, kv_pad_mask=None):
        kvn = self.kv_norm(kv)
        a, _ = self.attn(self.q_norm(q), kvn, kvn, key_padding_mask=kv_pad_mask, need_weights=False)
        q = q + a
        return q + self.ff(q)


class FilePerceiver(nn.Module):
    """[F, T, H] token states (+ pad mask) -> [F, m, d] file latents."""

    def __init__(self, hidden: int, d: int, m: int, depth: int = 1):
        super().__init__()
        self.lat = nn.Parameter(torch.randn(m, d) * 0.02)
        self.blocks = nn.ModuleList([XAttnBlock(d, hidden) for _ in range(depth)])

    def forward(self, states, pad_mask):
        q = self.lat.unsqueeze(0).expand(states.size(0), -1, -1)
        for b in self.blocks:
            q = b(q, states, pad_mask)
        return q


INPUT_KEY = {"pooled": "pooled", "files": "files", "tokens": "states"}


class RepoEncoder(nn.Module):
    def __init__(self, repr_: str, d: int, backbone_hidden: int = 1536, file_dim: int = 1024,
                 pooled_dim: int = 2048, m_file: int = 4, n_const: int = 64,
                 standardize: bool = False):
        super().__init__()
        self.repr = repr_
        self.standardize = standardize and repr_ in INPUT_KEY
        if self.standardize:
            dim = {"pooled": pooled_dim, "files": file_dim, "tokens": backbone_hidden}[repr_]
            self.register_buffer("in_mu", torch.zeros(dim))
            self.register_buffer("in_sd", torch.ones(dim))
        if repr_ == "pooled":
            self.proj = nn.Sequential(nn.LayerNorm(pooled_dim), nn.Linear(pooled_dim, 4 * d))
        elif repr_ == "files":
            self.proj = nn.Sequential(nn.LayerNorm(file_dim), nn.Linear(file_dim, d))
        elif repr_ == "tokens":
            self.perc = FilePerceiver(backbone_hidden, d, m_file)
        elif repr_ == "constant":
            self.const = nn.Parameter(torch.randn(n_const, d) * 0.02)
        else:
            raise ValueError(repr_)
        self.d = d

    @torch.no_grad()
    def fit_input_stats(self, inputs: List[Dict[str, torch.Tensor]]) -> None:
        """Per-feature mean / std of the raw inputs over training repos (z-scoring removes
        the outlier dimensions that every repo shares)."""
        if not self.standardize:
            return
        key = INPUT_KEY[self.repr]
        rows = []
        for x in inputs:
            v = x[key].float()
            if key == "states":
                v = v[~x["pad"]]
            v = v.reshape(-1, v.size(-1))
            if v.size(0) > 4096:
                v = v[torch.randperm(v.size(0), device=v.device)[:4096]]
            rows.append(v)
        v = torch.cat(rows)
        self.in_mu.copy_(v.mean(0))
        self.in_sd.copy_(v.std(0).clamp(min=1e-4))

    def _z(self, v: torch.Tensor) -> torch.Tensor:
        return (v.float() - self.in_mu) / self.in_sd if self.standardize else v.float()

    def forward(self, x: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Returns slots [S, d] and a pad mask [S] (True = pad) or None."""
        if self.standardize:
            k = INPUT_KEY[self.repr]
            x = {**x, k: self._z(x[k])}
        if self.repr == "pooled":
            return self.proj(x["pooled"].float()).view(4, self.d), None
        if self.repr == "files":
            return self.proj(x["files"].float()), None
        if self.repr == "tokens":
            lat = self.perc(x["states"].float(), x["pad"])       # [F, m, d]
            return lat.reshape(-1, self.d), None
        return self.const, None


class LoRAHyperNet(nn.Module):
    def __init__(self, type_dims: Dict[str, Tuple[int, int]], n_layers: int, rank: int,
                 d: int = 512, depth: int = 2, enc: Optional[RepoEncoder] = None,
                 standardize: bool = False, momentum: float = 0.98):
        super().__init__()
        self.types = sorted(type_dims)
        self.type_dims = type_dims
        self.n_layers, self.rank, self.d = n_layers, rank, d
        self.enc = enc
        # Cross-repo z-scoring of the query outputs (running stats over training repos)
        # with bias-free heads: a repo-independent adapter is impossible by construction,
        # so the shared part has to live in the base LoRA.
        self.standardize, self.momentum = standardize, momentum
        if standardize:
            n_q = n_layers * len(self.types)
            self.register_buffer("h_mu", torch.zeros(n_q, d))
            self.register_buffer("h_var", torch.ones(n_q, d))
            self.register_buffer("h_seen", torch.zeros((), dtype=torch.long))
        self.layer_emb = nn.Parameter(torch.randn(n_layers, d) * 0.02)
        self.type_emb = nn.Parameter(torch.randn(len(self.types), d) * 0.02)
        self.blocks = nn.ModuleList([XAttnBlock(d, d) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(d)
        self.heads_A = nn.ModuleDict()
        self.heads_B = nn.ModuleDict()
        for t in self.types:
            i, o = type_dims[t]
            self.heads_A[t] = nn.Linear(d, rank * i, bias=not standardize)
            self.heads_B[t] = nn.Linear(d, o * rank, bias=not standardize)
            nn.init.normal_(self.heads_A[t].weight, std=1.0 / math.sqrt(d * i))
            nn.init.zeros_(self.heads_B[t].weight)
            if not standardize:
                nn.init.zeros_(self.heads_A[t].bias)
                nn.init.zeros_(self.heads_B[t].bias)

    def queries(self) -> torch.Tensor:
        q = self.layer_emb[:, None, :] + self.type_emb[None, :, :]     # [L, T, d]
        return q.reshape(-1, self.d)

    def forward(self, slots: torch.Tensor, pad: Optional[torch.Tensor] = None
                ) -> Dict[str, Dict[str, torch.Tensor]]:
        """slots [R, S, d] for R repositories -> {"A": {type: [R, L, r, in]}, "B": ...}."""
        R = slots.size(0)
        q = self.queries().unsqueeze(0).expand(R, -1, -1)
        for b in self.blocks:
            q = b(q, slots, pad)
        q = self.out_norm(q)
        if self.standardize:
            if self.training:
                with torch.no_grad():
                    mu_b = q.mean(0)
                    var_b = (q - self.h_mu).pow(2).mean(0) if self.h_seen > 0 else q.var(0, False)
                    m = self.momentum if self.h_seen > 0 else 0.0
                    self.h_mu.mul_(m).add_((1 - m) * mu_b)
                    self.h_var.mul_(m).add_((1 - m) * var_b)
                    self.h_seen += R
            q = (q - self.h_mu) / self.h_var.clamp(min=1e-4).sqrt()
        q = q.view(R, self.n_layers, len(self.types), self.d)
        A, B = {}, {}
        # Adam moves every head weight by ~lr per step regardless of its size, so raw head
        # outputs grow by orders of magnitude within ~100 steps. Unit-norm A rows are
        # scale-invariant, and the 1/d multiplier on B makes its per-step change ~lr,
        # matching a directly trained LoRA B.
        for k, t in enumerate(self.types):
            i, o = self.type_dims[t]
            h = q[:, :, k]
            A[t] = F.normalize(self.heads_A[t](h).view(R, self.n_layers, self.rank, i), dim=-1)
            B[t] = self.heads_B[t](h).view(R, self.n_layers, o, self.rank) / self.d
        return {"A": A, "B": B}


def expand_to_modules(gen: Dict[str, Dict[str, torch.Tensor]], specs, sample_repo: torch.Tensor
                      ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Per-sample A/B for every wrapped module: index the R generated adapters by
    ``sample_repo`` [B] (values in 0..R-1)."""
    A, B = {}, {}
    for sp in specs:
        if sp.type not in gen["A"]:
            continue
        A[sp.full_name] = gen["A"][sp.type][:, sp.layer_idx][sample_repo]
        B[sp.full_name] = gen["B"][sp.type][:, sp.layer_idx][sample_repo]
    return A, B
