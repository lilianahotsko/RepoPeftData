#!/usr/bin/env python3
"""T3: function-body generation with execution, from the probe results.

For each repo whose suite has passing tests, candidate functions are defs (including
methods) in non-test source files with a 3-40 line body that passing tests execute.

* prompt (``prefix``): the file up to the end of the signature and docstring;
* target: the rest of the body (until the function's last line);
* ``tests``: up to 5 passing tests that execute the body's first statement;
* ``crossfile``: the body uses an identifier defined in another file of the repo.

Writes ``<out>/test.parquet`` (task ``t3``) and ``stats.json``; repos with at least
``--min-tasks`` tasks count as runnable for the go / no-go decision (40 repos).
"""

from __future__ import annotations

import argparse
import ast
import gzip
import json
import random
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hypernetwork"))
from build_api_digest import DEFAULT_REPO_ROOTS, resolve_repo  # noqa: E402
from code2lora_v2.data import repo_digests  # noqa: E402

WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
DEF_LINE = re.compile(r"^\s*(?:async\s+def|def|class)\s+(\w+)|^([A-Za-z_]\w*)\s*[:=]", re.M)


def show(repo: Path, path: str) -> str:
    return subprocess.run(["git", "-C", str(repo), "show", f"HEAD:{path}"], capture_output=True,
                          check=True).stdout.decode("utf-8", errors="replace")


def body_start(fn) -> int:
    """1-based line of the first body statement after an optional docstring."""
    b = fn.body
    if (b and isinstance(b[0], ast.Expr) and isinstance(getattr(b[0], "value", None), ast.Constant)
            and isinstance(b[0].value.value, str)):
        return b[1].lineno if len(b) > 1 else -1
    return b[0].lineno


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--t3-dir", default="/project/6095632/lhotsko/C2L_V2/t3")
    ap.add_argument("--out", default="/project/6095632/lhotsko/C2L_V2/tasks/t3")
    ap.add_argument("--repos-root", nargs="+", default=DEFAULT_REPO_ROOTS)
    ap.add_argument("--max-per-repo", type=int, default=30)
    ap.add_argument("--min-tasks", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows, per_repo = [], {}
    for f in sorted((Path(args.t3_dir) / "probe").glob("*.json.gz")):
        info = json.load(gzip.open(f, "rt"))
        repo_id = info.get("repo_id")
        lines = info.get("lines") or {}
        if not lines:
            continue
        repo = resolve_repo(args.repos_root, repo_id)
        digests = repo_digests(repo_id)
        defined_in = defaultdict(set)
        for path, _sha, dg in digests:
            for m in DEF_LINE.finditer(dg):
                defined_in[m.group(1) or m.group(2)].add(path)
        cands = []
        for path, cov in lines.items():
            try:
                src = show(repo, path)
                tree = ast.parse(src)
            except Exception:
                continue
            src_lines = src.splitlines(keepends=True)
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                bs = body_start(node)
                if bs < 0:
                    continue
                n_body = node.end_lineno - bs + 1
                if not (3 <= n_body <= 40):
                    continue
                tests = cov.get(str(bs))
                if not tests:
                    continue
                prefix = "".join(src_lines[: bs - 1])
                target = "".join(src_lines[bs - 1: node.end_lineno])
                if target.strip() in ("pass", "...") or "NotImplementedError" in target:
                    continue
                cross = any(len(n) > 3 and defined_in.get(n) and path not in defined_in[n]
                            for n in set(WORD.findall(target)))
                cands.append({"repo_id": repo_id, "path": path, "lineno": bs,
                              "end_lineno": node.end_lineno, "function": node.name,
                              "prefix": prefix, "target": target, "tests": json.dumps(tests[:5]),
                              "crossfile": bool(cross), "n_body_lines": n_body})
        random.Random(f"{args.seed}:{repo_id}").shuffle(cands)
        cands.sort(key=lambda c: not c["crossfile"])
        keep = cands[: args.max_per_repo]
        per_repo[repo_id] = len(keep)
        rows += keep
    for i, r in enumerate(rows):
        r["task_id"] = f"t3/test/{i}"
        r["split"] = "test"
        r["commit_sha"] = "HEAD"
        r["identifier"] = ""
        r["oracle_context"] = ""
        r["target_in_train_repo"] = False
        r["name_imported"] = False
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if rows:
        keys = list(rows[0])
        pq.write_table(pa.table({k: [r[k] for r in rows] for k in keys}), out / "test.parquet",
                       compression="zstd")
    runnable = sorted(r for r, n in per_repo.items() if n >= args.min_tasks)
    stats = {"n": len(rows), "repos_with_tasks": len(per_repo), "runnable_repos": len(runnable),
             "crossfile_frac": round(sum(r["crossfile"] for r in rows) / max(len(rows), 1), 3),
             "go": len(runnable) >= 40}
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    (out / "runnable_repos.txt").write_text("\n".join(runnable) + "\n")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
