#!/usr/bin/env python3
"""Add ``oracle_context_v2`` to cross-file task parquets (G1 fallback).

The v1 oracle is the API digest of the defining files. The v2 oracle follows
CrossCodeEval's oracle: it shows the code that makes the line predictable, namely

* the definition source of the target identifier in other files (signature, docstring
  and up to ``--def-lines`` lines; the enclosing class header for methods);
* up to ``--usages`` usage snippets (+-2 lines) of the identifier in other files,
  excluding any line identical to the target line.

Files are read at the item's commit. Output is written next to the input as
``<split>.parquet`` with the extra column (the input is replaced atomically).

    python create_dataset/add_usage_oracle.py --task t1 --splits ir_val cr_val train
"""

from __future__ import annotations

import argparse
import ast
import os
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_api_digest import DEFAULT_REPO_ROOTS, cat_blobs, ls_tree_py, resolve_repo  # noqa: E402

TASKS = Path("/project/6095632/lhotsko/C2L_V2/tasks")
WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
MAX_CHARS = 6000


def definitions(path: str, src: str, def_lines: int) -> Dict[str, List[str]]:
    """name -> source snippets of its definitions in this file."""
    try:
        tree = ast.parse(src)
    except Exception:
        return {}
    lines = src.splitlines()
    out: Dict[str, List[str]] = defaultdict(list)

    def snip(node, header=None):
        end = min(node.end_lineno, node.lineno + def_lines - 1)
        body = "\n".join(lines[node.lineno - 1: end])
        head = f"# {path}\n" + (header + "\n    ...\n" if header else "")
        return head + body

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out[node.name].append(snip(node))
        elif isinstance(node, ast.ClassDef):
            out[node.name].append(snip(node))
            header = lines[node.lineno - 1]
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    out[sub.name].append(snip(sub, header))
                    if sub.name == "__init__":
                        for st in ast.walk(sub):
                            if (isinstance(st, ast.Attribute) and isinstance(st.ctx, ast.Store)
                                    and isinstance(st.value, ast.Name) and st.value.id == "self"):
                                out[st.attr].append(f"# {path}\n{header}\n    ...\n" +
                                                    lines[st.lineno - 1])
                elif isinstance(sub, (ast.Assign, ast.AnnAssign)):
                    for t in (sub.targets if isinstance(sub, ast.Assign) else [sub.target]):
                        if isinstance(t, ast.Name):
                            out[t.id].append(f"# {path}\n{header}\n" + lines[sub.lineno - 1])
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            for t in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                if isinstance(t, ast.Name):
                    out[t.id].append(f"# {path}\n" + "\n".join(
                        lines[node.lineno - 1: min(node.end_lineno, node.lineno + 4)]))
    return out


def process(args) -> List[Tuple[str, str]]:
    repo_id, commit, items, roots, def_lines, n_usages = args
    repo = resolve_repo(roots, repo_id)
    try:
        files = ls_tree_py(repo, commit)
        srcs = cat_blobs(repo, [s for _p, s in files])
    except Exception:
        return [(tid, "") for tid, *_ in items]
    by_path = {p: srcs.get(s, "") for p, s in files}
    defs: Dict[str, List[str]] = defaultdict(list)
    occ: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
    for p, src in by_path.items():
        for name, sn in definitions(p, src, def_lines).items():
            defs[name] += [(p, s) for s in sn]
        for i, ln in enumerate(src.splitlines()):
            if ln.lstrip().startswith(("def ", "class ", "async def ", "import ", "from ", "#")):
                continue
            for w in set(WORD.findall(ln)):
                occ[w].append((p, i))
    out = []
    for tid, path, ident, target in items:
        parts, used = [], 0
        for p, sn in defs.get(ident, []):
            if p == path:
                continue
            parts.append(sn)
            used += len(sn)
            if used > MAX_CHARS // 2:
                break
        tnorm = target.strip()
        def_re = re.compile(rf"^\s*(self\.)?{re.escape(ident)}\s*(:[^=]*)?=[^=]")
        seen_files, k = set(), 0
        for p, i in occ.get(ident, []):
            if p == path or p in seen_files or k >= n_usages:
                continue
            ls = by_path[p].splitlines()
            if tnorm in ls[i] or def_re.match(ls[i]):
                continue
            parts.append(f"# usage in {p}\n" + "\n".join(ls[max(0, i - 2): i + 3]))
            seen_files.add(p)
            k += 1
        out.append((tid, "\n\n".join(parts)[:MAX_CHARS]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="t1")
    ap.add_argument("--splits", nargs="+", default=["train", "ir_val", "ir_test", "cr_val",
                                                     "cr_test", "ood_test"])
    ap.add_argument("--repos-root", nargs="+", default=DEFAULT_REPO_ROOTS)
    ap.add_argument("--def-lines", type=int, default=15)
    ap.add_argument("--usages", type=int, default=3)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 8)
    args = ap.parse_args()
    for split in args.splits:
        f = TASKS / args.task / f"{split}.parquet"
        df = pq.read_table(f).to_pandas()
        groups = []
        for (repo, commit), g in df.groupby(["repo_id", "commit_sha"]):
            groups.append((repo, commit, list(zip(g.task_id, g.path, g.identifier, g.target)),
                           args.repos_root, args.def_lines, args.usages))
        res = {}
        with ProcessPoolExecutor(args.workers) as ex:
            for r in ex.map(process, groups, chunksize=4):
                res.update(r)
        df["oracle_context_v2"] = df["task_id"].map(res).fillna("")
        tmp = f.with_suffix(".tmp.parquet")
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), tmp, compression="zstd")
        os.replace(tmp, f)
        nz = (df["oracle_context_v2"].str.len() > 0).mean()
        print(f"{args.task}/{split}: {len(df)} items, non-empty v2 oracle {nz:.3f}, "
              f"mean chars {df['oracle_context_v2'].str.len().mean():.0f}", flush=True)


if __name__ == "__main__":
    main()
