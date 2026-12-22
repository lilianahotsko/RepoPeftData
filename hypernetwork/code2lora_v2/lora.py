"""LoRA wrapper with a learned base adapter plus an optional per-sample generated one.

``y = W x + s_base * B_base A_base x + s_gen * B_gen[b] A_gen[b] x``

* ``A_base`` / ``B_base`` are ``nn.Parameter``s: the shared LoRA, the per-repo LoRA, or
  the hypernetwork's learned base LoRA.
* ``A_gen`` [B, r, in] / ``B_gen`` [B, out, r] (or unbatched [r, in] / [out, r]) are set
  per forward by a hypernetwork and keep their autograd graph.
"""

from __future__ import annotations

import contextlib
import math
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from code2lora_core import ModuleSpec, get_module_specs  # noqa: E402

DEFAULT_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class V2LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank_base: int, alpha_base: float,
                 rank_gen: int = 0, alpha_gen: float = 0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.in_features, self.out_features = base.in_features, base.out_features
        self.rank_base, self.rank_gen = rank_base, rank_gen
        self.s_base = alpha_base / max(rank_base, 1)
        self.s_gen = alpha_gen / max(rank_gen, 1)
        if rank_base > 0:
            self.A_base = nn.Parameter(torch.empty(rank_base, self.in_features))
            self.B_base = nn.Parameter(torch.zeros(self.out_features, rank_base))
            nn.init.kaiming_uniform_(self.A_base, a=math.sqrt(5))
        else:
            self.A_base = self.B_base = None
        self.A_gen: Optional[torch.Tensor] = None
        self.B_gen: Optional[torch.Tensor] = None
        self.enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if not self.enabled:
            return y
        dt = x.dtype
        if self.A_base is not None:
            y = y + self.s_base * ((x @ self.A_base.to(dt).t()) @ self.B_base.to(dt).t())
        if self.A_gen is not None:
            A, B = self.A_gen.to(dt), self.B_gen.to(dt)
            if A.dim() == 2:
                d = (x @ A.t()) @ B.t()
            else:
                d = torch.bmm(torch.bmm(x, A.transpose(1, 2)), B.transpose(1, 2))
            y = y + self.s_gen * d
        return y


def install(model: nn.Module, targets: List[str] = DEFAULT_TARGETS, rank_base: int = 16,
            alpha_base: float = 32.0, rank_gen: int = 0, alpha_gen: float = 0.0
            ) -> Dict[str, V2LoRALinear]:
    """Wrap every target linear; returns {full_name: module}. Base params stay fp32."""
    specs: List[ModuleSpec] = get_module_specs(model, targets)
    named = dict(model.named_modules())
    device = next(model.parameters()).device
    mods: Dict[str, V2LoRALinear] = {}
    for sp in specs:
        parent, attr = sp.full_name.rsplit(".", 1)
        orig = getattr(named[parent], attr)
        w = V2LoRALinear(orig, rank_base, alpha_base, rank_gen, alpha_gen).to(device)
        setattr(named[parent], attr, w)
        mods[sp.full_name] = w
    for p in model.parameters():
        p.requires_grad = False
    for m in mods.values():
        if m.A_base is not None:
            m.A_base.requires_grad = True
            m.B_base.requires_grad = True
    return mods


def base_parameters(mods: Dict[str, V2LoRALinear]) -> Iterable[nn.Parameter]:
    for m in mods.values():
        if m.A_base is not None:
            yield m.A_base
            yield m.B_base


def base_state(mods: Dict[str, V2LoRALinear]) -> Dict[str, torch.Tensor]:
    out = {}
    for n, m in mods.items():
        if m.A_base is not None:
            out[f"{n}.A"] = m.A_base.detach().to(torch.bfloat16).cpu()
            out[f"{n}.B"] = m.B_base.detach().to(torch.bfloat16).cpu()
    return out


def load_base_state(mods: Dict[str, V2LoRALinear], state: Dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for n, m in mods.items():
            m.A_base.copy_(state[f"{n}.A"].float())
            m.B_base.copy_(state[f"{n}.B"].float())


def reset_base(mods: Dict[str, V2LoRALinear], seed: int = 0) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for m in mods.values():
            if m.A_base is None:
                continue
            bound = 1.0 / math.sqrt(m.in_features)
            m.A_base.copy_(torch.empty_like(m.A_base, device="cpu").uniform_(-bound, bound,
                                                                             generator=g))
            m.B_base.zero_()


def set_generated(mods: Dict[str, V2LoRALinear], A: Dict[str, torch.Tensor],
                  B: Dict[str, torch.Tensor]) -> None:
    for n, m in mods.items():
        m.A_gen, m.B_gen = A.get(n), B.get(n)


def clear_generated(mods: Dict[str, V2LoRALinear]) -> None:
    for m in mods.values():
        m.A_gen = m.B_gen = None


@contextlib.contextmanager
def disabled(mods: Dict[str, V2LoRALinear]):
    """Run the bare backbone (teacher / pretrained baseline)."""
    for m in mods.values():
        m.enabled = False
    try:
        yield
    finally:
        for m in mods.values():
            m.enabled = True
