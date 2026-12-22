#!/usr/bin/env python3
"""Add ``rag_context`` (BM25 retrieval, no ground truth) to cross-file task parquets.

Corpus: 20-line windows (stride 10) of every other ``.py`` file of the repo at the
item's commit. Query: the last ``--query-lines`` lines of the prefix. The top windows
are concatenated (most relevant last, next to the prefix) up to ``--max-chars``.
This is the one-round retrieval (rg1) setting used by CrossCodeEval / RepoCoder.

    python create_dataset/add_rag_context.py --task t1
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Tuple

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_api_digest import DEFAULT_REPO_ROOTS, cat_blobs, ls_tree_py, resolve_repo  # noqa: E402

TASKS = Path("/project/6095632/lhotsko/C2L_V2/tasks")
TOK = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
WIN, STRIDE = 20, 10


class BM25:
    def __init__(self, docs: List[List[str]], k1: float = 1.5, b: float = 0.75):
        self.tf = [Counter(d) for d in docs]
        self.len = [len(d) for d in docs]
        self.avg = sum(self.len) / max(1, len(docs))
        df = Counter(w for d in self.tf for w in d)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.k1, self.b = k1, b

    def scores(self, q: List[str]) -> List[float]:
        q = [w for w in set(q) if w in self.idf]
        out = []
        for tf, ln in zip(self.tf, self.len):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * ln / self.avg)
            for w in q:
                f = tf.get(w)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (f + norm)
            out.append(s)
        return out


def process(args) -> List[Tuple[str, str]]:
    repo_id, commit, items, roots, qlines, max_chars = args
    repo = resolve_repo(roots, repo_id)
    try:
        files = ls_tree_py(repo, commit)
        srcs = cat_blobs(repo, [s for _p, s in files])
    except Exception:
        return [(tid, "") for tid, *_ in items]
    chunks: List[Tuple[str, str]] = []
    for p, s in files:
        ls = srcs.get(s, "").splitlines()
        for i in range(0, max(1, len(ls) - WIN + STRIDE), STRIDE):
            txt = "\n".join(ls[i:i + WIN])
            if txt.strip():
                chunks.append((p, txt))
    bm = BM25([TOK.findall(t) for _p, t in chunks])
    out = []
    for tid, path, prefix in items:
        q = TOK.findall("\n".join(prefix.splitlines()[-qlines:]))
        sc = bm.scores(q)
        order = sorted((i for i in range(len(chunks)) if chunks[i][0] != path),
                       key=lambda i: -sc[i])
        picked, used = [], 0
        for i in order[:20]:
            t = f"# {chunks[i][0]}\n{chunks[i][1]}"
            if used + len(t) > max_chars:
                break
            picked.append(t)
            used += len(t) + 2
        out.append((tid, "\n\n".join(reversed(picked))))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="t1")
    ap.add_argument("--splits", nargs="+", default=["ir_val", "ir_test", "cr_val", "cr_test",
                                                     "ood_test"])
    ap.add_argument("--repos-root", nargs="+", default=DEFAULT_REPO_ROOTS)
    ap.add_argument("--query-lines", type=int, default=10)
    ap.add_argument("--max-chars", type=int, default=6000)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 8)
    args = ap.parse_args()
    for split in args.splits:
        f = TASKS / args.task / f"{split}.parquet"
        df = pq.read_table(f).to_pandas()
        groups = [(repo, commit, list(zip(g.task_id, g.path, g.prefix)), args.repos_root,
                   args.query_lines, args.max_chars)
                  for (repo, commit), g in df.groupby(["repo_id", "commit_sha"])]
        res = {}
        with ProcessPoolExecutor(args.workers) as ex:
            for r in ex.map(process, groups, chunksize=2):
                res.update(r)
        df["rag_context"] = df["task_id"].map(res).fillna("")
        tmp = f.with_suffix(".tmp.parquet")
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), tmp, compression="zstd")
        os.replace(tmp, f)
        hit = df.apply(lambda r: r.identifier in r.rag_context, axis=1).mean()
        print(f"{args.task}/{split}: {len(df)} items, identifier in rag ctx {hit:.3f}, "
              f"mean chars {df['rag_context'].str.len().mean():.0f}", flush=True)


if __name__ == "__main__":
    main()
