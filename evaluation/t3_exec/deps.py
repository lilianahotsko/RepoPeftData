"""Dependency lists read straight from ``pyproject.toml`` (no build backend needed).

Covers PEP 621 ``project.dependencies`` and test/dev-like optional dependencies,
PEP 735 ``dependency-groups``, and Poetry main / group dependencies (names only).
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import List

_DEVLIKE = re.compile(r"test|dev|all|lint|ci", re.I)


def _poetry(deps) -> List[str]:
    out = []
    for name, spec in (deps or {}).items():
        if name.lower() == "python":
            continue
        if isinstance(spec, dict) and (spec.get("path") or spec.get("git")):
            continue
        out.append(name)
    return out


def project_deps(src: Path) -> List[str]:
    f = src / "pyproject.toml"
    if not f.exists():
        return []
    try:
        d = tomllib.loads(f.read_text())
    except Exception:
        return []
    out: List[str] = []
    proj = d.get("project", {})
    out += proj.get("dependencies", []) or []
    for k, v in (proj.get("optional-dependencies") or {}).items():
        if _DEVLIKE.search(k):
            out += v
    for k, v in (d.get("dependency-groups") or {}).items():
        if _DEVLIKE.search(k):
            out += [x for x in v if isinstance(x, str)]
    poetry = d.get("tool", {}).get("poetry", {})
    out += _poetry(poetry.get("dependencies"))
    out += _poetry(poetry.get("dev-dependencies"))
    for g in (poetry.get("group") or {}).values():
        out += _poetry(g.get("dependencies"))
    name = (proj.get("name") or poetry.get("name") or "").lower().replace("_", "-")
    clean = []
    for r in out:
        r = r.strip()
        base = re.split(r"[<>=!~\[; ]", r, 1)[0].lower().replace("_", "-")
        if r and base != name and r not in clean:
            clean.append(r)
    return clean
