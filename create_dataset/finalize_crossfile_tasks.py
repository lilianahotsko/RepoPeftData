#!/usr/bin/env python3
"""Merge cross-file task shards into per-split parquets with leakage flags.

* Duplicates are removed per split on (repo, path, identifier, target, last 300 prefix
  chars) -- in T2 an unchanged file yields the same item at consecutive commits; the
  earliest commit is kept.
* ``target_in_train_repo``: the stripped target line also occurs as a train-split target
  of the same repository (in-repo leakage; IR / T2 report results with and without).
* ``target_in_train_any``: the stripped target line occurs as a train target of any
  repository (boilerplate; relevant for cross-repo splits).
* ``task_id`` = ``<task>/<split>/<n>``; ``stats.json`` summarises every split.

    python create_dataset/finalize_crossfile_tasks.py --task t1 \
        --shards-dir $V2/tasks/t1/shards --out-dir $V2/tasks/t1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=["t1", "t2"])
    ap.add_argument("--shards-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    files = sorted(Path(args.shards_dir).glob("*.parquet"))
    df = pd.concat([pq.read_table(f).to_pandas() for f in files], ignore_index=True)
    n0 = len(df)
    df["_tail"] = df["prefix"].str[-300:]
    df = df.sort_values(["repo_id", "split", "commit_index", "path", "lineno"], kind="stable")
    df = df.drop_duplicates(["repo_id", "split", "path", "identifier", "target", "_tail"])
    df = df.drop(columns="_tail").reset_index(drop=True)

    tnorm = df["target"].str.strip()
    train = df["split"] == "train"
    train_pairs = set(zip(df.loc[train, "repo_id"], tnorm[train]))
    train_any = set(tnorm[train])
    df["target_in_train_repo"] = [(r, t) in train_pairs and s != "train"
                                  for r, t, s in zip(df["repo_id"], tnorm, df["split"])]
    df["target_in_train_any"] = [t in train_any and s != "train"
                                 for t, s in zip(tnorm, df["split"])]

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stats = {"task": args.task, "n_raw": n0, "n_dedup": len(df), "splits": {}}
    for split, g in df.groupby("split", sort=True):
        g = g.reset_index(drop=True).copy()
        g.insert(0, "task_id", [f"{args.task}/{split}/{i}" for i in range(len(g))])
        pq.write_table(pa.Table.from_pandas(g, preserve_index=False), out / f"{split}.parquet",
                       compression="zstd")
        stats["splits"][split] = {
            "n": len(g), "repos": int(g["repo_id"].nunique()),
            "commits": int(g["commit_sha"].nunique()),
            "target_chars_mean": round(float(g["target"].str.len().mean()), 1),
            "prefix_chars_median": int(g["prefix"].str.len().median()),
            "oracle_chars_mean": round(float(g["oracle_context"].str.len().mean()), 1),
            "name_imported": round(float(g["name_imported"].mean()), 3),
            "test_file": round(float(g["is_test_file"].mean()), 3),
            "target_in_train_repo": round(float(g["target_in_train_repo"].mean()), 3),
            "target_in_train_any": round(float(g["target_in_train_any"].mean()), 3),
        }
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
