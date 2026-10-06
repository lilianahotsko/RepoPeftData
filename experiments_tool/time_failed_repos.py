"""Time the git+AST walk for the repositories that hit the Exp D prep timeout.

``expD_gguf_accuracy.prep_repo`` wraps only ``process_repo`` in the timeout, so
the four excluded cross-repository repos failed in the history walk and not in
adapter generation. This measures how long that walk actually needs, which is
what decides whether raising ``--repo-timeout`` recovers them.

Commit count does not predict the cost: QuixiAI/Hexis timed out at 420s with
118 commits while agronholm/anyio finished with 1,252, so the walk has to be
measured per repository rather than extrapolated.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DEFAULT_REPOS = [
    "QuixiAI/Hexis",
    "graphql-python/graphql-core",
    "octodns/octodns",
    "python-cmd2/cmd2",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos-root", required=True)
    ap.add_argument("--repos", nargs="*", default=DEFAULT_REPOS)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from c2l.git_pipeline import process_repo

    root = Path(args.repos_root)
    rows = []
    for i, repo in enumerate(args.repos, 1):
        path = root / repo
        if not path.exists():
            rows.append({"repo": repo, "error": "missing"})
            print(f"[{i}/{len(args.repos)}] {repo}: MISSING", flush=True)
            continue
        t0 = time.perf_counter()
        try:
            res = process_repo(path, repo_id=repo)
            dt = time.perf_counter() - t0
            rows.append({
                "repo": repo,
                "walk_s": round(dt, 1),
                "kept_commits": res.kept_commits,
                "split_boundary_index": res.split_boundary_index,
                # the 420s ceiling is what excluded these from Table 2
                "over_420s": dt > 420,
            })
            print(f"[{i}/{len(args.repos)}] {repo}: {dt:.1f}s "
                  f"kept={res.kept_commits}", flush=True)
        except Exception as e:
            dt = time.perf_counter() - t0
            rows.append({"repo": repo, "walk_s": round(dt, 1),
                         "error": f"{type(e).__name__}: {e}"})
            print(f"[{i}/{len(args.repos)}] {repo}: FAILED after {dt:.1f}s: {e}",
                  flush=True)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"walks": rows}, indent=2))

    done = [r for r in rows if "walk_s" in r and "error" not in r]
    if done:
        print(f"\ntotal walk time {sum(r['walk_s'] for r in done):.0f}s "
              f"over {len(done)} repos; slowest "
              f"{max(r['walk_s'] for r in done):.0f}s")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
