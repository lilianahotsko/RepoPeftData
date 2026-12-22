"""Task loading, prompt construction and digest access for the v2 cross-file tasks.

Prompt layout (all conditions share it, so token budgets are comparable)::

    [context block]        only for context conditions (oracle / RAG / long context)
    # file: <path>\n
    <prefix up to cursor>  left-truncated to the remaining budget

The completion target is the rest of the cursor line followed by ``\\n``.
"""

from __future__ import annotations

import hashlib
import json
import random
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd
import pyarrow.dataset as pads
import pyarrow.parquet as pq
import torch

V2_ROOT = Path("/project/6095632/lhotsko/C2L_V2")
TASKS_ROOT = V2_ROOT / "tasks"
DIGESTS_ROOT = V2_ROOT / "digests"
CTX_HEADER = "# Repository context: API digests of related files\n"
CTX_FOOTER = "\n# --- end of repository context ---\n\n"

DEFAULT_MAX_PROMPT_TOKENS = 4096
DEFAULT_MAX_CTX_TOKENS = 2048


def load_items(task: str, split: str, repos: Optional[Sequence[str]] = None,
               per_repo: int = 0, clean: bool = False, seed: int = 0,
               max_repos: int = 0) -> pd.DataFrame:
    """Items of ``task``/``split``; ``per_repo`` caps items per repo (seeded sample),
    ``clean`` drops targets that also occur as train targets of the same repo."""
    df = pq.read_table(TASKS_ROOT / task / f"{split}.parquet").to_pandas()
    if repos is not None:
        df = df[df["repo_id"].isin(set(repos))]
    if clean and "target_in_train_repo" in df:
        df = df[~df["target_in_train_repo"]]
    if max_repos:
        keep = sorted(df["repo_id"].unique())
        random.Random(seed).shuffle(keep)
        df = df[df["repo_id"].isin(set(keep[:max_repos]))]
    if per_repo:
        key = [hashlib.md5(f"{seed}:{t}".encode()).hexdigest() for t in df["task_id"]]
        df = (df.assign(_k=key).sort_values(["repo_id", "_k"]).groupby("repo_id").head(per_repo)
                .drop(columns="_k").sort_index())
    return df.reset_index(drop=True)


def context_ids(tok, ctx: Optional[str], max_ctx_tokens: int) -> List[int]:
    if not ctx:
        return []
    ids = tok(CTX_HEADER + ctx.strip(), add_special_tokens=False)["input_ids"]
    ids = ids[: max(0, max_ctx_tokens - 16)]
    return ids + tok(CTX_FOOTER, add_special_tokens=False)["input_ids"]


def prompt_ids(tok, path: str, prefix: str, ctx: Optional[str] = None,
               max_prompt_tokens: int = DEFAULT_MAX_PROMPT_TOKENS,
               max_ctx_tokens: int = DEFAULT_MAX_CTX_TOKENS) -> List[int]:
    c = context_ids(tok, ctx, max_ctx_tokens)
    body = tok(f"# file: {path}\n" + prefix, add_special_tokens=False)["input_ids"]
    keep = max(1, max_prompt_tokens - len(c))
    return c + body[-keep:]


def target_ids(tok, target: str) -> List[int]:
    return tok(target + "\n", add_special_tokens=False)["input_ids"]


def collate_lm(prompts: List[List[int]], targets: List[List[int]], pad_id: int
               ) -> Dict[str, torch.Tensor]:
    """Right-padded ``input_ids`` / ``attention_mask`` / ``labels`` (-100 on prompt)."""
    seqs = [p + t for p, t in zip(prompts, targets)]
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    lab = torch.full((len(seqs), L), -100, dtype=torch.long)
    for i, (p, t) in enumerate(zip(prompts, targets)):
        n = len(p) + len(t)
        ids[i, :n] = torch.tensor(p + t)
        att[i, :n] = 1
        lab[i, len(p):n] = torch.tensor(t)
    return {"input_ids": ids, "attention_mask": att, "labels": lab}


# ---------------------------------------------------------------------------
# Digests
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def digest_shard_map(digests_dir: str = str(DIGESTS_ROOT)) -> Dict[str, str]:
    out = {}
    for f in sorted((Path(digests_dir) / "blobs").glob("*.parquet")):
        for r in set(pq.read_table(f, columns=["repo_id"])["repo_id"].to_pylist()):
            out[r] = f.name
    return out


def repo_digests(repo_id: str, commit: Optional[str] = None,
                 digests_dir: str = str(DIGESTS_ROOT)) -> List[Tuple[str, str, str]]:
    """[(path, blob_sha, digest)] at ``commit`` (HEAD if None), sorted by path."""
    shard = digest_shard_map(digests_dir)[repo_id]
    flt = pads.field("repo_id") == repo_id
    t = pads.dataset(str(Path(digests_dir) / "trees" / shard)).to_table(
        columns=["commit_sha", "is_head", "path", "blob_sha"], filter=flt).to_pandas()
    t = t[t["is_head"]] if commit is None else t[t["commit_sha"] == commit]
    b = pads.dataset(str(Path(digests_dir) / "blobs" / shard)).to_table(
        columns=["blob_sha", "digest"], filter=flt).to_pandas()
    dig = dict(zip(b["blob_sha"], b["digest"]))
    rows = [(p, s, dig.get(s, "")) for p, s in zip(t["path"], t["blob_sha"])]
    return sorted(rows)


def is_test_path(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    return name.startswith("test_") or name.endswith("_test.py") or "/tests/" in f"/{path}" \
        or name == "conftest.py"


def slug(repo_id: str) -> str:
    return repo_id.replace("/", "__")


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))
