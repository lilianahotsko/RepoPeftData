#!/usr/bin/env python3
"""T3 step 4 (compute node, offline): execute generated function bodies.

Inputs: one or more ``--preds name=dir`` pairs, each a directory of ``preds_*.jsonl``
written with ``--gen body`` (fields ``task_id``, ``pred``). For every repo the venv is
built once (``probe_repo.setup_env``); each prediction is spliced into its file in
place of the reference body, the task's covering tests run, and the file is restored.

Writes ``<out>/<name>/exec_<shard>.jsonl`` and a summary with pass@1 per system
(all tasks and the cross-file subset), plus the reference body as a sanity check.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_repo import DEFAULT_REPO_ROOTS, run_tests, setup_env, slug  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preds", nargs="+", required=True, help="name=dir pairs")
    ap.add_argument("--tasks", default="/project/6095632/lhotsko/C2L_V2/tasks/t3/test.parquet")
    ap.add_argument("--t3-dir", default="/project/6095632/lhotsko/C2L_V2/t3")
    ap.add_argument("--out", required=True)
    ap.add_argument("--repos-root", nargs="+", default=DEFAULT_REPO_ROOTS)
    ap.add_argument("--shard-i", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--work-root", default=os.environ.get("SLURM_TMPDIR", "/tmp"))
    args = ap.parse_args()

    tasks = pq.read_table(args.tasks).to_pandas().set_index("task_id")
    systems = {"reference": {t: r.target for t, r in tasks.iterrows()}}
    for spec in args.preds:
        name, d = spec.split("=", 1)
        systems[name] = {}
        for f in Path(d).glob("preds_*.jsonl"):
            for l in open(f):
                r = json.loads(l)
                systems[name][r["task_id"]] = r["pred"]
    repos = sorted(tasks["repo_id"].unique())[args.shard_i::args.num_shards]
    out = Path(args.out)
    results = defaultdict(list)
    for repo in repos:
        work = Path(args.work_root) / f"t3x_{slug(repo)}"
        info = setup_env(repo, args.repos_root, Path(args.t3_dir) / "wheelhouse", work)
        g = tasks[tasks["repo_id"] == repo]
        for tid, t in g.iterrows():
            fpath = work / "src" / t.path
            orig = fpath.read_text()
            lines = orig.splitlines(keepends=True)
            tests = json.loads(t.tests)
            for name, preds in systems.items():
                if tid not in preds:
                    continue
                body = preds[tid] if preds[tid].endswith("\n") else preds[tid] + "\n"
                new = "".join(lines[: t.lineno - 1]) + body + "".join(lines[t.end_lineno:])
                fpath.write_text(new)
                res = run_tests(work, tests, per_test_timeout=60, total_timeout=300)
                ok = res["rc"] == 0 and len(res["passed"]) > 0 and not res["failed"]
                results[name].append({"task_id": tid, "repo_id": repo, "pass": ok,
                                      "crossfile": bool(t.crossfile), "rc": res["rc"]})
            fpath.write_text(orig)
        shutil.rmtree(work, ignore_errors=True)
        print(f"{repo}: {len(g)} tasks; install={info.get('install')}", flush=True)
    summary = {}
    for name, rows in results.items():
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        with open(d / f"exec_shard{args.shard_i}of{args.num_shards}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        cf = [r for r in rows if r["crossfile"]]
        summary[name] = {"n": len(rows), "pass@1": sum(r["pass"] for r in rows) / max(len(rows), 1),
                         "crossfile_pass@1": sum(r["pass"] for r in cf) / max(len(cf), 1)}
    (out / f"summary_shard{args.shard_i}of{args.num_shards}.json").write_text(
        json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
