#!/usr/bin/env python3
"""Resolve and clone CrossCodeEval repositories (login node; needs network).

CrossCodeEval names repositories ``<owner>-<name>-<short sha>``; owner and name may
contain dashes, so every split is tried with ``git ls-remote``. Each repo is cloned
bare into ``<out>/<owner>/<name>/.git`` (few files, readable by the digest builder),
and HEAD is pinned to the listed commit.

Writes ``<out>/../repo_map.json``: {cceval_repo: {"repo_id", "commit", "ok", "error"}}.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ENV = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}


def _run(cmd, timeout=600):
    return subprocess.run(cmd, capture_output=True, text=True, env=ENV, timeout=timeout)


def resolve(name: str):
    parts = name.split("-")
    short = parts[-1]
    body = parts[:-1]
    for k in range(1, len(body)):
        owner, repo = "-".join(body[:k]), "-".join(body[k:])
        r = _run(["git", "ls-remote", "--heads", f"https://github.com/{owner}/{repo}"], 60)
        if r.returncode == 0:
            return f"{owner}/{repo}", short
    return None, short


def fetch(name: str, out: Path) -> dict:
    try:
        repo_id, short = resolve(name)
        if repo_id is None:
            return {"repo_id": None, "commit": None, "ok": False, "error": "unresolved"}
        dest = out / repo_id / ".git"
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            r = _run(["git", "clone", "--bare", "--quiet", f"https://github.com/{repo_id}", str(dest)],
                     1800)
            if r.returncode != 0:
                return {"repo_id": repo_id, "commit": None, "ok": False, "error": r.stderr[-300:]}
        r = _run(["git", "-C", str(dest), "rev-parse", "--verify", f"{short}^{{commit}}"])
        if r.returncode != 0:
            return {"repo_id": repo_id, "commit": None, "ok": False, "error": "commit missing"}
        full = r.stdout.strip()
        _run(["git", "-C", str(dest), "update-ref", "--no-deref", "HEAD", full])
        return {"repo_id": repo_id, "commit": full, "ok": True, "error": ""}
    except Exception as e:  # network timeouts etc.
        return {"repo_id": None, "commit": None, "ok": False, "error": repr(e)[:300]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repos-txt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = [l.strip() for l in open(args.repos_txt) if l.strip()]
    map_path = out.parent / "repo_map.json"
    done = json.loads(map_path.read_text()) if map_path.exists() else {}
    todo = [n for n in names if not done.get(n, {}).get("ok")]
    with ThreadPoolExecutor(args.workers) as ex:
        for k, (n, res) in enumerate(zip(todo, ex.map(lambda n: fetch(n, out), todo))):
            done[n] = res
            if (k + 1) % 20 == 0:
                map_path.write_text(json.dumps(done, indent=1))
                print(f"{k + 1}/{len(todo)} ok={sum(v['ok'] for v in done.values())}", flush=True)
    map_path.write_text(json.dumps(done, indent=1))
    print(f"done: ok={sum(v['ok'] for v in done.values())}/{len(names)}", flush=True)


if __name__ == "__main__":
    main()
