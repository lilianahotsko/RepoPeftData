#!/usr/bin/env python3
"""Merge sharded prediction JSONLs from full_qa_test_eval.sbatch."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def merge(pred_dir: Path, suite: str, num_shards: int, out: Path) -> int:
    paths = sorted(pred_dir.glob(f"{suite}_shard*of{num_shards}.jsonl"))
    seen: set = set()
    n = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fo:
        for p in paths:
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                key = (r.get("repo_id"), r.get("commit_sha"), r.get("prefix"))
                if key in seen:
                    continue
                seen.add(key)
                fo.write(line + "\n")
                n += 1
    print(f"merged {len(paths)} shards -> {out} ({n} rows, {len(seen)} unique keys)")
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--suite", required=True, choices=["cr_test", "ir_test"])
    ap.add_argument("--num-shards", type=int, default=4)
    args = ap.parse_args()
    d = Path(args.pred_dir)
    merge(d, args.suite, args.num_shards, d / f"{args.suite}_all.jsonl")


if __name__ == "__main__":
    main()
