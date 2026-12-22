"""Encoder inputs per repository snapshot for each representation.

* ``pooled`` / ``files`` read the per-blob Qwen3-Embedding cache
  (``static_commit/cache/<owner>__<name>/blob_embeddings.f16.npy`` + ``blob_shas.txt``).
* ``tokens`` runs the frozen backbone (LoRA disabled) over each file's API digest and
  keeps the hidden states of ``state_layer``.

Files are ordered non-test first, then by digest length, and capped at ``max_files``.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .data import is_test_path, repo_digests, slug

BLOB_CACHE = Path("/scratch/lhotsko/REPO_DATASET/static_commit/cache")


@lru_cache(maxsize=64)
def _blob_cache(repo_id: str) -> Optional[Tuple[Dict[str, int], np.ndarray]]:
    d = BLOB_CACHE / slug(repo_id)
    if not (d / "blob_shas.txt").exists():
        return None
    shas = (d / "blob_shas.txt").read_text().split()
    emb = np.load(d / "blob_embeddings.f16.npy", mmap_mode="r")
    return {s: i for i, s in enumerate(shas)}, emb


def select_files(rows: List[Tuple[str, str, str]], max_files: int) -> List[Tuple[str, str, str]]:
    rows = [r for r in rows if r[2]]
    rows.sort(key=lambda r: (is_test_path(r[0]), -len(r[2]), r[0]))
    return rows[:max_files]


def file_vectors(repo_id: str, rows: List[Tuple[str, str, str]]) -> Optional[np.ndarray]:
    c = _blob_cache(repo_id)
    if c is None:
        return None
    idx, emb = c
    ii = [idx[s] for _p, s, _d in rows if s in idx]
    if not ii:
        return None
    return np.asarray(emb[sorted(ii)], dtype=np.float32)


def pooled_vector(vecs: np.ndarray) -> np.ndarray:
    v = np.concatenate([vecs.mean(0), vecs.max(0)])
    return v / (np.linalg.norm(v) + 1e-8)


@torch.no_grad()
def digest_states(model, tok, rows: List[Tuple[str, str, str]], file_tokens: int,
                  state_layer: int, batch_files: int = 32) -> Dict[str, torch.Tensor]:
    """{"states": [F, T, H] bf16, "pad": [F, T] bool} for the selected digests."""
    enc = [tok(d, add_special_tokens=False)["input_ids"][:file_tokens] for _p, _s, d in rows]
    enc = [e if e else [tok.eos_token_id] for e in enc]
    T = max(len(e) for e in enc)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    out = []
    dev = next(model.parameters()).device
    for s in range(0, len(enc), batch_files):
        chunk = enc[s: s + batch_files]
        ids = torch.full((len(chunk), T), pad_id, dtype=torch.long)
        att = torch.zeros((len(chunk), T), dtype=torch.long)
        for i, e in enumerate(chunk):
            ids[i, :len(e)] = torch.tensor(e)
            att[i, :len(e)] = 1
        h = model.model(input_ids=ids.to(dev), attention_mask=att.to(dev),
                        output_hidden_states=True).hidden_states[state_layer]
        out.append(h.to(torch.bfloat16))
    states = torch.cat(out, 0)
    pad = torch.ones(states.shape[:2], dtype=torch.bool, device=dev)
    for i, e in enumerate(enc):
        pad[i, :len(e)] = False
    return {"states": states, "pad": pad}


class RepoInputs:
    """Builds (and caches on CPU for vector representations) encoder inputs."""

    def __init__(self, repr_: str, model=None, tok=None, max_files: int = 256,
                 file_tokens: int = 384, state_layer: int = 16):
        self.repr = repr_
        self.model, self.tok = model, tok
        self.max_files, self.file_tokens, self.state_layer = max_files, file_tokens, state_layer
        self._cache: Dict[Tuple[str, Optional[str]], Dict[str, torch.Tensor]] = {}

    def rows(self, repo_id: str, commit: Optional[str] = None):
        return select_files(repo_digests(repo_id, commit), self.max_files)

    def get(self, repo_id: str, commit: Optional[str] = None, rows=None,
            device: str = "cuda") -> Dict[str, torch.Tensor]:
        if self.repr == "constant":
            return {}
        key = (repo_id, commit)
        explicit = rows is not None
        if self.repr in ("pooled", "files") and key in self._cache and not explicit:
            return {k: v.to(device) for k, v in self._cache[key].items()}
        rows = rows if explicit else self.rows(repo_id, commit)
        if self.repr == "tokens":
            from .lora import disabled  # local import: avoids a cycle at module load
            mods = getattr(self.model, "_v2_mods", None)
            if mods is not None:
                with disabled(mods):
                    return digest_states(self.model, self.tok, rows, self.file_tokens,
                                         self.state_layer)
            return digest_states(self.model, self.tok, rows, self.file_tokens, self.state_layer)
        vecs = file_vectors(repo_id, rows)
        if vecs is None:
            vecs = np.zeros((1, 1024), dtype=np.float32)
        x = ({"pooled": torch.from_numpy(pooled_vector(vecs))} if self.repr == "pooled"
             else {"files": torch.from_numpy(vecs)})
        if not explicit:
            self._cache[key] = x
        return {k: v.to(device) for k, v in x.items()}
