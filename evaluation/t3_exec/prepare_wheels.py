#!/usr/bin/env python3
"""T3 step 1 (login node, network): collect wheels for each candidate repo.

For every repo, the HEAD tree is exported to a temp dir and ``pip wheel`` builds or
downloads wheels for the project's dependencies (extras test/tests/testing/dev),
any ``requirements*.txt``, the test tooling, and common build backends, into one
shared wheelhouse. Compute nodes later install offline from it
(``probe_repo.py``). Writes ``<out>/wheels_status.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "create_dataset"))
from build_api_digest import DEFAULT_REPO_ROOTS, resolve_repo  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deps import project_deps  # noqa: E402

TOOLS = ["pytest", "pytest-timeout", "pytest-cov", "coverage", "pytest-asyncio", "pytest-mock"]
BACKENDS = ["setuptools", "wheel", "hatchling", "hatch-vcs", "setuptools-scm", "poetry-core",
            "flit-core", "pdm-backend", "Cython", "uv-build", "maturin", "scikit-build-core"]
EXTRAS = "[test,tests,testing,dev]"
PIP_ENV = {**os.environ, "PIP_NO_INPUT": "1", "SETUPTOOLS_SCM_PRETEND_VERSION": "0.0.0"}


def export_head(repo: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    arch = subprocess.run(["git", "-C", str(repo), "archive", "--format=tar", "HEAD"],
                          capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(dest)], input=arch, check=True)


def req_files(src: Path):
    out = []
    for pat in ("requirements*.txt", "requirements/*.txt", "*requirements*.txt"):
        out += [p for p in src.glob(pat) if p.is_file()]
    return sorted(set(out))


def prepare(repo_id: str, roots, wh: Path, timeout: int) -> dict:
    repo = resolve_repo(roots, repo_id)
    tmp = Path(tempfile.mkdtemp(prefix="t3w_"))
    try:
        src = tmp / "src"
        export_head(repo, src)
        has_proj = any((src / f).exists() for f in ("pyproject.toml", "setup.py", "setup.cfg"))
        cmd = [sys.executable, "-m", "pip", "wheel", "--wheel-dir", str(wh), "--prefer-binary",
               "--ignore-requires-python", "--quiet", *TOOLS, *BACKENDS]
        if has_proj:
            cmd.append(f"{src}{EXTRAS}")
        for r in req_files(src):
            cmd += ["-r", str(r)]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           env=PIP_ENV)
        ok = p.returncode == 0
        if not ok and has_proj:
            # Retry without extras / requirements files (e.g. unresolvable dev pins).
            cmd2 = [sys.executable, "-m", "pip", "wheel", "--wheel-dir", str(wh),
                    "--prefer-binary", "--ignore-requires-python", "--quiet", *TOOLS, *BACKENDS,
                    str(src)]
            p = subprocess.run(cmd2, capture_output=True, text=True, timeout=timeout, env=PIP_ENV)
            ok = p.returncode == 0
        deps = project_deps(src)
        deps_ok = True
        if deps:
            # Dependencies read from pyproject, so they are available even when the
            # project itself cannot be built offline.
            pd = subprocess.run([sys.executable, "-m", "pip", "wheel", "--wheel-dir", str(wh),
                                 "--prefer-binary", "--ignore-requires-python", "--quiet", *deps],
                                capture_output=True, text=True, timeout=timeout, env=PIP_ENV)
            deps_ok = pd.returncode == 0
        ok = ok or deps_ok
        return {"ok": ok, "has_project": has_proj, "n_deps": len(deps), "deps_ok": deps_ok, "n_req_files": len(req_files(src)),
                "err": "" if ok else p.stderr[-800:]}
    except subprocess.TimeoutExpired:
        return {"ok": False, "err": "timeout"}
    except Exception as e:
        return {"ok": False, "err": repr(e)[:500]}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-ids-file", required=True)
    ap.add_argument("--out", default="/project/6095632/lhotsko/C2L_V2/t3")
    ap.add_argument("--repos-root", nargs="+", default=DEFAULT_REPO_ROOTS)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=1200)
    args = ap.parse_args()
    out = Path(args.out)
    wh = out / "wheelhouse"
    wh.mkdir(parents=True, exist_ok=True)
    status_p = out / "wheels_status.json"
    status = json.loads(status_p.read_text()) if status_p.exists() else {}
    repos = [l.strip() for l in open(args.repo_ids_file) if l.strip()]
    todo = [r for r in repos if not status.get(r, {}).get("ok")]
    with ThreadPoolExecutor(args.workers) as ex:
        for k, (r, res) in enumerate(zip(todo, ex.map(
                lambda r: prepare(r, args.repos_root, wh, args.timeout), todo))):
            status[r] = res
            status_p.write_text(json.dumps(status, indent=1))
            print(f"{k + 1}/{len(todo)} {r} ok={res['ok']}", flush=True)
    print(f"done: {sum(v['ok'] for v in status.values())}/{len(repos)} ok; "
          f"{len(list(wh.iterdir()))} wheels", flush=True)


if __name__ == "__main__":
    main()
