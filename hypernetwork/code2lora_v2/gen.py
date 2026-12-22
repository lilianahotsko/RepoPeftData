"""Greedy single-line completion and the cross-file metrics (EM, edit similarity,
identifier match)."""

from __future__ import annotations

import difflib
import re
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
from transformers import StoppingCriteria, StoppingCriteriaList


class _NewlineStop(StoppingCriteria):
    def __init__(self, newline_ids: torch.Tensor, start: int):
        self.newline_ids = newline_ids
        self.start = start

    def __call__(self, input_ids, scores, **kw):
        gen = input_ids[:, self.start:]
        return torch.isin(gen, self.newline_ids).any(dim=1)


_NL_CACHE: Dict[int, torch.Tensor] = {}


def newline_token_ids(tok, device) -> torch.Tensor:
    key = id(tok)
    if key not in _NL_CACHE:
        ids = [i for i in range(len(tok)) if "\n" in tok.decode([i])]
        _NL_CACHE[key] = torch.tensor(ids, dtype=torch.long)
    return _NL_CACHE[key].to(device)


@torch.no_grad()
def complete_lines(model, tok, prompts: List[List[int]], batch_size: int = 16,
                   max_new_tokens: int = 48,
                   before_batch: Optional[Callable[[List[int]], None]] = None) -> List[str]:
    """First generated line for each prompt (greedy). ``before_batch(indices)`` lets the
    caller install per-sample adapters for the rows of the upcoming batch."""
    device = next(model.parameters()).device
    nl = newline_token_ids(tok, device)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    out: List[str] = [""] * len(prompts)
    for s in range(0, len(order), batch_size):
        idx = order[s: s + batch_size]
        L = max(len(prompts[i]) for i in idx)
        ids = torch.full((len(idx), L), pad, dtype=torch.long)
        att = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):
            p = prompts[i]
            ids[r, L - len(p):] = torch.tensor(p)
            att[r, L - len(p):] = 1
        if before_batch is not None:
            before_batch(idx)
        gen = model.generate(
            input_ids=ids.to(device), attention_mask=att.to(device), do_sample=False,
            max_new_tokens=max_new_tokens, pad_token_id=pad,
            stopping_criteria=StoppingCriteriaList([_NewlineStop(nl, L)]))
        for r, i in enumerate(idx):
            text = tok.decode(gen[r, L:], skip_special_tokens=True)
            out[i] = text.split("\n", 1)[0]
    return out


def _def_indent(prefix_text: str) -> int:
    for ln in reversed(prefix_text.splitlines()):
        s = ln.lstrip()
        if s.startswith(("def ", "async def ")):
            return len(ln) - len(s)
    return 0


def truncate_body(text: str, def_indent: int) -> str:
    """Keep generated lines until the first non-empty line indented <= the def line."""
    out = []
    for ln in text.splitlines(keepends=True):
        s = ln.strip()
        if s and (len(ln) - len(ln.lstrip())) <= def_indent:
            break
        out.append(ln)
    return "".join(out).rstrip() + "\n"


@torch.no_grad()
def complete_bodies(model, tok, prompts: List[List[int]], prefixes: List[str],
                    batch_size: int = 8, max_new_tokens: int = 384,
                    before_batch: Optional[Callable[[List[int]], None]] = None) -> List[str]:
    """Greedy function-body completion, truncated where the function ends."""
    device = next(model.parameters()).device
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    out: List[str] = [""] * len(prompts)
    for s in range(0, len(order), batch_size):
        idx = order[s: s + batch_size]
        L = max(len(prompts[i]) for i in idx)
        ids = torch.full((len(idx), L), pad, dtype=torch.long)
        att = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):
            ids[r, L - len(prompts[i]):] = torch.tensor(prompts[i])
            att[r, L - len(prompts[i]):] = 1
        if before_batch is not None:
            before_batch(idx)
        gen = model.generate(input_ids=ids.to(device), attention_mask=att.to(device),
                             do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=pad)
        for r, i in enumerate(idx):
            text = tok.decode(gen[r, L:], skip_special_tokens=True)
            out[i] = truncate_body(text, _def_indent(prefixes[i]))
    return out


def score(pred: str, target: str, identifier: str) -> Dict[str, float]:
    p, t = pred.strip(), target.strip()
    return {
        "em": float(p == t),
        "es": difflib.SequenceMatcher(None, p, t).ratio(),
        "id_match": float(bool(re.match(r"\s*" + re.escape(identifier) + r"\b", pred))),
    }


def summarize(rows: Sequence[Dict], n_boot: int = 1000, seed: int = 0) -> Dict[str, float]:
    """Means plus repo-clustered bootstrap 95% CI for EM."""
    if not rows:
        return {}
    out = {k: float(np.mean([r[k] for r in rows])) for k in ("em", "es", "id_match")}
    out["n"] = len(rows)
    by_repo: Dict[str, List[float]] = {}
    for r in rows:
        by_repo.setdefault(r["repo_id"], []).append(r["em"])
    repos = list(by_repo)
    out["repos"] = len(repos)
    rng = np.random.default_rng(seed)
    sums = np.array([sum(by_repo[r]) for r in repos])
    cnts = np.array([len(by_repo[r]) for r in repos])
    bs = []
    for _ in range(n_boot):
        k = rng.integers(0, len(repos), len(repos))
        bs.append(sums[k].sum() / max(cnts[k].sum(), 1))
    out["em_lo"], out["em_hi"] = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    return out


def paired_diff(a: Sequence[Dict], b: Sequence[Dict], key: str = "em", n_boot: int = 2000,
                seed: int = 0) -> Dict[str, float]:
    """Repo-clustered bootstrap of mean(a) - mean(b) over items matched by task_id."""
    bmap = {r["task_id"]: r for r in b}
    pairs = [(r["repo_id"], r[key] - bmap[r["task_id"]][key]) for r in a if r["task_id"] in bmap]
    if not pairs:
        return {}
    by_repo: Dict[str, List[float]] = {}
    for repo, d in pairs:
        by_repo.setdefault(repo, []).append(d)
    repos = list(by_repo)
    sums = np.array([sum(by_repo[r]) for r in repos])
    cnts = np.array([len(by_repo[r]) for r in repos])
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        k = rng.integers(0, len(repos), len(repos))
        bs.append(sums[k].sum() / cnts[k].sum())
    return {"diff": float(sums.sum() / cnts.sum()), "lo": float(np.percentile(bs, 2.5)),
            "hi": float(np.percentile(bs, 97.5)), "n": len(pairs), "repos": len(repos)}
