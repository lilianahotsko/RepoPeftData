#!/usr/bin/env python3
"""T3 step 2 (compute node, offline): install a repo and record which tests pass and
which lines each passing test executes.

The HEAD tree is exported to node-local storage, a venv is built offline from the
shared wheelhouse plus the Compute Canada wheelhouse, and pytest runs once with
per-test coverage contexts. Output: ``<out>/probe/<owner>__<name>.json.gz`` with
install / test status, passed node ids and {file: {line: [test ids]}} for source files.

``setup_env`` / ``run_tests`` are reused by ``run_exec.py``.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "create_dataset"))
from build_api_digest import DEFAULT_REPO_ROOTS, resolve_repo  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deps import project_deps  # noqa: E402

CC_WHEELS = ["/cvmfs/soft.computecanada.ca/custom/python/wheelhouse/gentoo2023/x86-64-v4",
             "/cvmfs/soft.computecanada.ca/custom/python/wheelhouse/gentoo2023/x86-64-v3",
             "/cvmfs/soft.computecanada.ca/custom/python/wheelhouse/gentoo2023/generic",
             "/cvmfs/soft.computecanada.ca/custom/python/wheelhouse/generic"]
TOOLS = ["pytest", "pytest-timeout", "pytest-cov", "coverage", "pytest-asyncio", "pytest-mock"]
COVRC = """[run]
relative_files = True
omit = */site-packages/*
[json]
show_contexts = True
"""


def slug(repo_id: str) -> str:
    return repo_id.replace("/", "__")


def _pip(venv: Path, wh: Path, *args, timeout=1800) -> subprocess.CompletedProcess:
    links = []
    for d in [str(wh)] + CC_WHEELS:
        links += ["--find-links", d]
    env = {**os.environ, "SETUPTOOLS_SCM_PRETEND_VERSION": "0.0.0", "PIP_NO_INPUT": "1"}
    return subprocess.run([str(venv / "bin" / "python"), "-m", "pip", "install", "--isolated",
                           "--no-index", "--quiet", *links, *args],
                          capture_output=True, text=True, timeout=timeout, env=env)


def setup_env(repo_id: str, roots, wh: Path, work: Path) -> Dict:
    """Export HEAD to ``work/src`` and build ``work/venv``. Returns an info dict."""
    repo = resolve_repo(roots, repo_id)
    src, venv = work / "src", work / "venv"
    shutil.rmtree(work, ignore_errors=True)
    src.mkdir(parents=True)
    arch = subprocess.run(["git", "-C", str(repo), "archive", "--format=tar", "HEAD"],
                          capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(src)], input=arch, check=True)
    subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)
    info = {"repo_id": repo_id}
    p = _pip(venv, wh, *TOOLS, "setuptools", "wheel")
    info["tools_ok"] = p.returncode == 0
    info["install"] = "none"
    has_proj = any((src / f).exists() for f in ("pyproject.toml", "setup.py", "setup.cfg"))
    if has_proj:
        for spec in (f"{src}[test,tests,testing,dev]", str(src)):
            p = _pip(venv, wh, "-e", spec)
            if p.returncode == 0:
                info["install"] = "editable"
                break
        info["install_err"] = "" if info["install"] != "none" else p.stderr[-600:]
    deps = project_deps(src)
    if deps:
        p = _pip(venv, wh, *deps)
        if p.returncode != 0:
            for dep in deps:
                _pip(venv, wh, dep, timeout=600)
    info["n_deps"] = len(deps)
    reqs = sorted(set(src.glob("requirements*.txt")) | set(src.glob("requirements/*.txt")))
    for r in reqs:
        _pip(venv, wh, "-r", str(r))
    info["n_req_files"] = len(reqs)
    return info


def test_env(work: Path) -> Dict[str, str]:
    src = work / "src"
    pp = [str(src)] + ([str(src / "src")] if (src / "src").is_dir() else [])
    return {**os.environ, "PYTHONPATH": os.pathsep.join(pp), "HOME": str(work),
            "PYTHONDONTWRITEBYTECODE": "1", "NO_PROXY": "*", "http_proxy": "http://0.0.0.0:9",
            "https_proxy": "http://0.0.0.0:9"}


def run_tests(work: Path, tests: Optional[List[str]] = None, per_test_timeout: int = 60,
              total_timeout: int = 1800, coverage: bool = False) -> Dict:
    """Run pytest in ``work/src``; returns {"rc", "passed": [...], "failed": [...], ...}."""
    src, py = work / "src", work / "venv" / "bin" / "python"
    cmd = [str(py), "-m", "pytest", "-q", "-rA", "-p", "no:cacheprovider", "--color=no",
           "--continue-on-collection-errors", f"--timeout={per_test_timeout}", "-o", "addopts="]
    if coverage:
        (work / "covrc").write_text(COVRC)
        cmd += ["--cov=.", "--cov-context=test", f"--cov-config={work / 'covrc'}",
                f"--cov-report=json:{work / 'cov.json'}"]
    cmd += tests or []
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=src, capture_output=True, text=True, timeout=total_timeout,
                           env=test_env(work))
        out, rc = p.stdout, p.returncode
    except subprocess.TimeoutExpired as e:
        out, rc = (e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) \
            else (e.stdout or ""), -9
    passed = [l.split(" ", 1)[1].strip() for l in out.splitlines() if l.startswith("PASSED ")]
    failed = [l.split(" ", 1)[1].split(" - ")[0].strip() for l in out.splitlines()
              if l.startswith(("FAILED ", "ERROR "))]
    return {"rc": rc, "passed": passed, "failed": failed, "seconds": round(time.time() - t0, 1),
            "tail": out[-1500:]}


def line_contexts(work: Path, passed: set) -> Dict[str, Dict[str, List[str]]]:
    f = work / "cov.json"
    if not f.exists():
        return {}
    cov = json.loads(f.read_text())
    out: Dict[str, Dict[str, List[str]]] = {}
    for path, d in cov.get("files", {}).items():
        name = path.rsplit("/", 1)[-1]
        if name.startswith("test_") or "/tests/" in f"/{path}" or name == "conftest.py":
            continue
        lines = {}
        for ln, ctxs in (d.get("contexts") or {}).items():
            tests = sorted({c.split("|")[0] for c in ctxs if c.endswith("|run")} & passed)
            if tests:
                lines[ln] = tests
        if lines:
            out[path] = lines
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-ids-file", required=True)
    ap.add_argument("--index", type=int, default=-1, help="Probe only this line (array task).")
    ap.add_argument("--out", default="/project/6095632/lhotsko/C2L_V2/t3")
    ap.add_argument("--repos-root", nargs="+", default=DEFAULT_REPO_ROOTS)
    ap.add_argument("--work-root", default=os.environ.get("SLURM_TMPDIR", "/tmp"))
    args = ap.parse_args()
    out = Path(args.out)
    (out / "probe").mkdir(parents=True, exist_ok=True)
    repos = [l.strip() for l in open(args.repo_ids_file) if l.strip()]
    if args.index >= 0:
        repos = repos[args.index: args.index + 1]
    for repo in repos:
        dest = out / "probe" / f"{slug(repo)}.json.gz"
        work = Path(args.work_root) / f"t3_{slug(repo)}"
        t0 = time.time()
        try:
            info = setup_env(repo, args.repos_root, out / "wheelhouse", work)
            res = run_tests(work, coverage=True)
            info.update(n_passed=len(res["passed"]), n_failed=len(res["failed"]), rc=res["rc"],
                        test_seconds=res["seconds"], tail=res["tail"], passed=res["passed"],
                        lines=line_contexts(work, set(res["passed"])))
        except Exception as e:
            info = {"repo_id": repo, "error": repr(e)[:800]}
        info["total_seconds"] = round(time.time() - t0, 1)
        with gzip.open(dest, "wt") as f:
            json.dump(info, f)
        shutil.rmtree(work, ignore_errors=True)
        print(f"{repo}: passed={info.get('n_passed')} failed={info.get('n_failed')} "
              f"install={info.get('install')} {info['total_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
