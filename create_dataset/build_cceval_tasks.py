#!/usr/bin/env python3
"""T4: CrossCodeEval Python line completion in the v2 task format.

* ``oracle_context``: CrossCodeEval's BM25 oracle fragments (retrieved with the ground
  truth; upper bound and distillation teacher).
* ``rag_context``: CrossCodeEval's prompt-retrieved BM25 fragments (realistic RAG).
* Repositories that are also in RepoPeftBench (train / cr / ir / OOD) are dropped.
* Digests for the encoder come from ``build_api_digest.py --repo-ids-file`` over the
  bare clones made by ``cceval_fetch_repos.py`` (HEAD pinned to the listed commit).

Writes ``<out>/test.parquet`` and ``<out>/repo_ids.txt``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_api_digest import repo_ids_from_splits  # noqa: E402

IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def read(path: Path):
    return {json.loads(l)["metadata"]["task_id"]: json.loads(l) for l in open(path)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cceval-dir", default="/project/6095632/lhotsko/C2L_V2/cceval")
    ap.add_argument("--splits-dir", default="/scratch/lhotsko/REPO_DATASET")
    ap.add_argument("--ood-jsonl", default="/scratch/lhotsko/REPO_DATASET/ood_repos_100.jsonl")
    ap.add_argument("--out", default="/project/6095632/lhotsko/C2L_V2/tasks/t4")
    args = ap.parse_args()

    d = Path(args.cceval_dir)
    base = read(d / "python/line_completion.jsonl")
    oracle = read(d / "python/line_completion_oracle_bm25.jsonl")
    rag = read(d / "python/line_completion_rg1_bm25.jsonl")
    rmap = json.loads((d / "repo_map.json").read_text())
    ours = {r.lower() for r in repo_ids_from_splits(Path(args.splits_dir), Path(args.ood_jsonl))}

    rows, dropped = [], {"unresolved": 0, "overlap": 0}
    for i, (tid, it) in enumerate(sorted(base.items(), key=lambda kv: int(kv[0].split("/")[-1]))):
        m = it["metadata"]
        info = rmap.get(m["repository"], {})
        if not info.get("ok"):
            dropped["unresolved"] += 1
            continue
        if info["repo_id"].lower() in ours:
            dropped["overlap"] += 1
            continue
        gt = it["groundtruth"]
        idm = IDENT.search(gt)
        ident = idm.group(0) if idm else ""
        imp = bool(ident) and any(
            re.match(r"\s*(from \S+ import |import )", ln) and re.search(rf"\b{re.escape(ident)}\b", ln)
            for ln in it["prompt"].splitlines())
        path = m["file"]
        rows.append({
            "task_id": f"t4/test/{len(rows)}", "cceval_id": tid, "repo_id": info["repo_id"],
            "split": "test", "commit_sha": info["commit"], "path": path,
            "lineno": int(m["groundtruth_start_lineno"]) + 1, "col": -1, "identifier": ident,
            "prefix": it["prompt"], "target": gt.rstrip("\n"), "name_imported": imp,
            "oracle_context": oracle[tid]["crossfile_context"]["text"],
            "rag_context": rag[tid]["crossfile_context"]["text"], "oracle_paths": "[]",
            "is_test_file": "test" in path.rsplit("/", 1)[-1], "anchor_sha": info["commit"],
            "commit_index": -1, "changed_since_anchor": False,
            "target_in_train_repo": False, "target_in_train_any": False})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0])
    pq.write_table(pa.table({k: [r[k] for r in rows] for k in keys}), out / "test.parquet",
                   compression="zstd")
    repos = sorted({r["repo_id"] for r in rows})
    (out / "repo_ids.txt").write_text("\n".join(repos) + "\n")
    stats = {"n": len(rows), "repos": len(repos), "dropped": dropped, "source_n": len(base)}
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
