#!/usr/bin/env python3
"""Per-file API digests + symbol tables for RepoPeftBench v2 (Code2LoRA v2).

Every Python blob reachable from a repo's HEAD (and, optionally, from every commit
of its evolution timeline) gets

* ``digest``: imports, module constants, class / function signatures with the first
  docstring line -- the repository input to the Code2LoRA v2 encoder;
* ``symbols``: JSON list of definitions ``[name, kind, qualname, lineno, signature]``
  used by the cross-file task builders to resolve identifiers and oracle context.

Blobs are read through git objects (``ls-tree`` + ``cat-file --batch``), never from
the working tree, and are content-addressed: a blob is digested once however many
commits contain it, which is what lets Code2LoRA-Evo v2 re-encode only touched files.

Outputs (per shard)::

    <out>/blobs/shard{i}of{n}.parquet   repo_id, blob_sha, n_lines, parse_ok, digest, symbols
    <out>/trees/shard{i}of{n}.parquet   repo_id, commit_sha, is_head, path, blob_sha

    python create_dataset/build_api_digest.py --out-dir $OUT --shard-i 0 --num-shards 16 \
        --timeline-parquets $SCRATCH/REPO_DATASET/commit_parquet_hf_v2/commits/*.parquet
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pyarrow as pa
import pyarrow.dataset as pads
import pyarrow.parquet as pq

SKIP_DIRS = {
    ".git", "venv", ".venv", "env", ".env", "site-packages", "node_modules", "build",
    "dist", "__pycache__", ".tox", ".nox", ".eggs", "vendor", "_vendor", "third_party",
    "thirdparty", "external", "extern",
}
MAX_BLOB_BYTES = 400_000
MAX_DIGEST_CHARS = 4000
DEFAULT_REPO_ROOTS = ["/scratch/lhotsko/REPO_DATASET/repositories",
                      "/scratch/lhotsko/REPO_DATASET/repositories_ood"]
MAX_CONST_REPR = 60


def repo_ids_from_splits(splits_dir: Path, ood_jsonl: Optional[Path]) -> List[str]:
    ids = set()
    for s in ("train", "cr_val", "cr_test"):
        d = json.loads((splits_dir / f"{s}.json").read_text())
        ids |= set((d["repositories"] if isinstance(d, dict) and "repositories" in d else d).keys())
    if ood_jsonl and ood_jsonl.exists():
        for line in ood_jsonl.read_text().splitlines():
            if line.strip():
                ids.add(json.loads(line)["full_name"])
    return sorted(ids)


def timeline_commits(parquets: List[Path]) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for p in parquets:
        t = pads.dataset(str(p)).to_table(columns=["repo_id", "commit_sha"])
        for r, s in zip(t["repo_id"].to_pylist(), t["commit_sha"].to_pylist()):
            out.setdefault(r, []).append(s)
    return {r: sorted(set(v)) for r, v in out.items()}


def _git(repo: Path, *args: str, input_bytes: Optional[bytes] = None) -> bytes:
    return subprocess.run(["git", "-C", str(repo), *args], input=input_bytes,
                          capture_output=True, check=True).stdout


def ls_tree_py(repo: Path, commit: str) -> List[Tuple[str, str]]:
    """[(path, blob_sha)] for every .py blob at ``commit`` outside vendored dirs."""
    out = []
    raw = _git(repo, "ls-tree", "-r", "--full-tree", "-l", "-z", commit)
    for rec in raw.split(b"\0"):
        if not rec:
            continue
        meta, path = rec.split(b"\t", 1)
        mode, typ, sha, size = meta.split()
        p = path.decode("utf-8", "replace")
        if typ != b"blob" or not p.endswith(".py"):
            continue
        if size != b"-" and int(size) > MAX_BLOB_BYTES:
            continue
        if any(part in SKIP_DIRS for part in p.split("/")[:-1]):
            continue
        out.append((p, sha.decode()))
    return out


def cat_blobs(repo: Path, shas: List[str]) -> Dict[str, str]:
    if not shas:
        return {}
    raw = _git(repo, "cat-file", "--batch", input_bytes=("\n".join(shas) + "\n").encode())
    out, i = {}, 0
    while i < len(raw):
        nl = raw.index(b"\n", i)
        header = raw[i:nl].split()
        i = nl + 1
        if len(header) < 3 or header[1] != b"blob":
            continue
        size = int(header[2])
        out[header[0].decode()] = raw[i:i + size].decode("utf-8", "replace")
        i += size + 1
    return out


def _first_doc_line(node) -> str:
    doc = ast.get_docstring(node, clean=True)
    lines = doc.strip().splitlines() if doc else []
    return lines[0][:160] if lines else ""


def _sig(fn) -> str:
    try:
        args = ast.unparse(fn.args)
    except Exception:
        args = "..."
    ret = ""
    if fn.returns is not None:
        try:
            ret = " -> " + ast.unparse(fn.returns)
        except Exception:
            pass
    prefix = "async def " if isinstance(fn, ast.AsyncFunctionDef) else "def "
    return f"{prefix}{fn.name}({args}){ret}"


def _const_repr(node) -> Optional[str]:
    try:
        s = ast.unparse(node)
    except Exception:
        return None
    return s if len(s) <= MAX_CONST_REPR else s[:MAX_CONST_REPR] + "..."


def digest_source(path: str, src: str) -> Tuple[bool, str, list]:
    """(parse_ok, digest_text, symbols) for one file."""
    lines = [f"# file: {path}"]
    symbols: list = []
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError, RecursionError):
        return False, "\n".join(lines + src.splitlines()[:20])[:MAX_DIGEST_CHARS], symbols
    mdoc = _first_doc_line(tree)
    if mdoc:
        lines.append(f'"""{mdoc}"""')
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            try:
                lines.append(ast.unparse(node))
            except Exception:
                pass
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if isinstance(t, ast.Name):
                    val = _const_repr(node.value) if node.value is not None else None
                    lines.append(f"{t.id} = {val}" if val else t.id)
                    symbols.append([t.id, "var", t.id, node.lineno, lines[-1]])
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            sig = _sig(node)
            lines.append(sig)
            d = _first_doc_line(node)
            if d:
                lines.append(f'    """{d}"""')
            symbols.append([node.name, "function", node.name, node.lineno, sig])
        elif isinstance(node, ast.ClassDef):
            try:
                bases = ", ".join(ast.unparse(b) for b in node.bases)
            except Exception:
                bases = ""
            head = f"class {node.name}({bases}):" if bases else f"class {node.name}:"
            lines.append(head)
            symbols.append([node.name, "class", node.name, node.lineno, head])
            d = _first_doc_line(node)
            if d:
                lines.append(f'    """{d}"""')
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    sig = _sig(sub)
                    lines.append("    " + sig)
                    symbols.append([sub.name, "method", f"{node.name}.{sub.name}", sub.lineno, sig])
                elif isinstance(sub, (ast.Assign, ast.AnnAssign)):
                    targets = sub.targets if isinstance(sub, ast.Assign) else [sub.target]
                    for t in targets:
                        if isinstance(t, ast.Name):
                            lines.append(f"    {t.id}")
                            symbols.append([t.id, "attr", f"{node.name}.{t.id}", sub.lineno, t.id])
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub.name == "__init__":
                    for st in ast.walk(sub):
                        if (isinstance(st, ast.Attribute) and isinstance(st.ctx, ast.Store)
                                and isinstance(st.value, ast.Name) and st.value.id == "self"):
                            symbols.append([st.attr, "attr", f"{node.name}.{st.attr}",
                                            getattr(st, "lineno", sub.lineno), f"self.{st.attr}"])
    return True, "\n".join(lines)[:MAX_DIGEST_CHARS], symbols


def resolve_repo(roots, repo_id: str) -> Path:
    """First ``root/repo_id`` that is a git clone (falls back to the first root)."""
    roots = [roots] if isinstance(roots, (str, Path)) else list(roots)
    for r in roots:
        if (Path(r) / repo_id / ".git").exists():
            return Path(r) / repo_id
    return Path(roots[0]) / repo_id


def process_repo(args) -> Tuple[list, list]:
    repo_id, repos_root, commits = args
    repo = resolve_repo(repos_root, repo_id)
    blob_rows, tree_rows = [], []
    if not (repo / ".git").exists():
        return blob_rows, tree_rows
    try:
        head = _git(repo, "rev-parse", "HEAD").decode().strip()
    except subprocess.CalledProcessError:
        return blob_rows, tree_rows
    seen_blobs = set()
    for commit in [head] + [c for c in commits if c != head]:
        try:
            files = ls_tree_py(repo, commit)
        except subprocess.CalledProcessError:
            continue
        for p, b in files:
            tree_rows.append((repo_id, commit, commit == head, p, b))
        todo = {b: p for p, b in files if b not in seen_blobs}
        if not todo:
            continue
        try:
            srcs = cat_blobs(repo, list(todo))
        except subprocess.CalledProcessError:
            continue
        for b, src in srcs.items():
            try:
                ok, dig, syms = digest_source(todo[b], src)
            except Exception:
                ok, dig, syms = False, f"# file: {todo[b]}", []
            blob_rows.append((repo_id, b, src.count("\n") + 1, ok, dig, json.dumps(syms)))
            seen_blobs.add(b)
    return blob_rows, tree_rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repos-root", nargs="+", default=DEFAULT_REPO_ROOTS)
    ap.add_argument("--splits-dir", default="/scratch/lhotsko/REPO_DATASET")
    ap.add_argument("--ood-jsonl", default="/scratch/lhotsko/REPO_DATASET/ood_repos_100.jsonl")
    ap.add_argument("--timeline-parquets", nargs="*", default=[])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--shard-i", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--limit-repos", type=int, default=0)
    ap.add_argument("--only-repos-file", default="",
                    help="Restrict to repo ids listed (one per line) in this file.")
    ap.add_argument("--tag-prefix", default="", help="Output file name prefix, e.g. 'ood_'.")
    ap.add_argument("--repo-ids-file", default="",
                    help="Use exactly these repo ids instead of the benchmark splits.")
    args = ap.parse_args()

    if args.repo_ids_file:
        repos = sorted({l.strip() for l in open(args.repo_ids_file) if l.strip()})
    else:
        repos = repo_ids_from_splits(Path(args.splits_dir), Path(args.ood_jsonl))
    if args.only_repos_file:
        keep = {l.strip() for l in open(args.only_repos_file) if l.strip()}
        repos = [r for r in repos if r in keep]
    if args.limit_repos:
        repos = repos[: args.limit_repos]
    repos = [r for i, r in enumerate(repos) if i % args.num_shards == args.shard_i]
    timeline = timeline_commits([Path(p) for p in args.timeline_parquets])
    print(f"[digest] shard {args.shard_i}/{args.num_shards}: {len(repos)} repos, "
          f"{sum(len(timeline.get(r, [])) for r in repos)} timeline commits", flush=True)

    blobs, trees = [], []
    jobs = [(r, args.repos_root, timeline.get(r, [])) for r in repos]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for k, (b, t) in enumerate(ex.map(process_repo, jobs, chunksize=1)):
            blobs += b
            trees += t
            if (k + 1) % 10 == 0:
                print(f"  {k + 1}/{len(jobs)} repos, {len(blobs)} blobs, {len(trees)} tree rows",
                      flush=True)

    out = Path(args.out_dir)
    (out / "blobs").mkdir(parents=True, exist_ok=True)
    (out / "trees").mkdir(parents=True, exist_ok=True)
    tag = f"{args.tag_prefix}shard{args.shard_i}of{args.num_shards}"
    cols = list(zip(*blobs)) if blobs else [[]] * 6
    pq.write_table(pa.table({
        "repo_id": pa.array(cols[0], pa.string()), "blob_sha": pa.array(cols[1], pa.string()),
        "n_lines": pa.array(cols[2], pa.int32()), "parse_ok": pa.array(cols[3], pa.bool_()),
        "digest": pa.array(cols[4], pa.string()), "symbols": pa.array(cols[5], pa.string()),
    }), out / "blobs" / f"{tag}.parquet", compression="zstd")
    cols = list(zip(*trees)) if trees else [[]] * 5
    pq.write_table(pa.table({
        "repo_id": pa.array(cols[0], pa.string()), "commit_sha": pa.array(cols[1], pa.string()),
        "is_head": pa.array(cols[2], pa.bool_()), "path": pa.array(cols[3], pa.string()),
        "blob_sha": pa.array(cols[4], pa.string()),
    }), out / "trees" / f"{tag}.parquet", compression="zstd")
    print(f"[digest] wrote {len(blobs)} blobs, {len(trees)} tree rows -> {out}", flush=True)


if __name__ == "__main__":
    main()
