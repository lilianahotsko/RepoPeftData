#!/usr/bin/env python3
"""Build a live-only Space data directory on CPU, without the GPU cache.

GRU contexts and prompts are real; predictions are left empty, so the app
answers every assertion live. Replaced by build_space_data.py output once the
precompute job is done.

    python hf_space_demo/tools/build_prototype_data.py --out-dir DATA --repos pypa/pipx msiemens/tinydb
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from build_space_data import github_meta  # noqa: E402
from c2l.core import CommitGRU  # noqa: E402

COMMITS = "/scratch/lhotsko/REPO_DATASET/commit_parquet_hf_v2/commits/cr_test.parquet"
QNAS = "/scratch/lhotsko/REPO_DATASET/code2lora_snapshots_hf/qna/cr_test.parquet"


def load_gru() -> CommitGRU:
    state = torch.load(hf_hub_download("code2lora/code2lora-gru", "code2lora_gru.pt"),
                       map_location="cpu", weights_only=False, mmap=True)
    gc = state.get("gru_config") or {}
    gru = CommitGRU(int(gc.get("diff_input_dim", 2048)), int(gc.get("repo_state_dim", 2048)),
                    int(gc.get("hidden_dim", 2048)))
    gru.load_state_dict(state["gru_state"])
    return gru.eval()


@torch.no_grad()
def build_repo(repo: str, out: Path, gru: CommitGRU, tok, max_input: int = 4096) -> dict:
    safe = repo.replace("/", "__")
    ct = pq.read_table(COMMITS, filters=[("repo_id", "=", repo)]).to_pylist()
    ct.sort(key=lambda r: r["commit_index"])
    by_sha = defaultdict(list)
    for q in pq.read_table(QNAS, columns=["repo_id", "commit_sha", "test_file", "lineno", "test_function",
                                          "prefix", "target"], filters=[("repo_id", "=", repo)]).to_pylist():
        by_sha[q["commit_sha"]].append(q)

    h = gru.init_hidden(torch.tensor(ct[0]["repo_state_embedding"]).unsqueeze(0))
    ctx = []
    for r in ct:
        h = gru.step(torch.tensor(r["diff_embedding"]).unsqueeze(0), h)
        ctx.append(gru.context(h).float())
    np.save(out / f"{safe}.ctx.npy", torch.cat(ctx).numpy().astype(np.float32))

    bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    commits, qnas = [], []
    for k, r in enumerate(ct):
        group = []
        for q in by_sha[r["commit_sha"]][:8]:
            ids = ([bos] + tok.encode(q["prefix"], add_special_tokens=False))[-max_input:]
            had_bos = ids[0] == bos
            group.append({"k": k, "test_file": q["test_file"], "lineno": int(q["lineno"] or 0),
                          "test_function": q["test_function"] or "",
                          "prompt": tok.decode(ids[1:] if had_bos else ids), "had_bos": had_bos,
                          "n_prompt_tokens": len(ids), "target": q["target"],
                          "base_pred": None, "base_em": None, "c2l_pred": None, "c2l_em": None})
        qnas.append(group)
        commits.append({"sha": r["commit_sha"], "commit_index": r["commit_index"],
                        "timestamp": r["commit_timestamp"], "n_new_assertions": r["n_new_assertions"],
                        "diff_preview": (r["production_code_diff"] or "")[:6000],
                        "n_qnas": len(group), "base_em": None, "c2l_em": None, "time_travel": False})
    with gzip.open(out / f"{safe}.json.gz", "wt", encoding="utf-8") as f:
        json.dump({"repo_id": repo, "commits": commits, "qnas": qnas,
                   "max_input_tokens": max_input, "max_new_tokens": 64}, f)
    print(f"[{repo}] {len(commits)} commits, {sum(map(len, qnas))} qnas", flush=True)
    return {"repo_id": repo, "safe": safe, "n_commits": len(commits), "n_qnas": sum(map(len, qnas)),
            "base_em": None, "c2l_em": None, "n_time_travel": 0,
            "first_date": commits[0]["timestamp"], "last_date": commits[-1]["timestamp"],
            **github_meta(repo)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--repos", nargs="+", required=True)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    gru = load_gru()
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-1.5B")
    index = [build_repo(r, out, gru, tok) for r in args.repos]
    (out / "index.json").write_text(json.dumps(index, indent=1))
    print(f"wrote {len(index)} repos to {out}")


if __name__ == "__main__":
    main()
