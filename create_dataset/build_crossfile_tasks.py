#!/usr/bin/env python3
"""RepoPeftBench v2 cross-file completion tasks (T1 static, T2 change-dependent).

A target starts at an identifier that

* is defined in *another* file of the same repository at the task's commit,
* is not defined in the current file and does not occur anywhere before the cursor
  (so it cannot be copied from the prefix),
* is not a builtin / keyword / common container method, and is not a generic name
  defined in many repositories (``--generic-repo-frac``).

The target is the rest of the line from that identifier (trailing comment removed);
the prefix is the file up to the cursor. Each item carries ``oracle_context``: the
API digests of the files defining the identifier (imported files first) -- the
upper-bound / distillation-teacher context.

T1 (``--mode static``): every repo at HEAD. Training repos are split by file
(hash of path) into train / ir_val / ir_test; cr_val / cr_test / ood_test repos keep
their repository split.

T2 (``--mode evo``): commits of the v2 evolution timeline. A target qualifies only if
its identifier is *changed since the anchor* (first timeline commit): not defined at
the anchor, or defined there with a different signature. Train-split commits of
training repos give Evo training items; test / val commits and cross-repo timelines
give evaluation items. Each item records the anchor and the commit so stale
(anchor-only) conditioning can be compared with up-to-date conditioning.

    python create_dataset/build_crossfile_tasks.py --mode static --digests-dir $V2/digests \
        --out-dir $V2/tasks/t1 --shard-i 0 --num-shards 16
"""

from __future__ import annotations

import argparse
import builtins
import hashlib
import io
import json
import keyword
import os
import random
import re
import subprocess
import tokenize
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pyarrow as pa
import pyarrow.dataset as pads
import pyarrow.parquet as pq

from build_api_digest import DEFAULT_REPO_ROOTS, cat_blobs, repo_ids_from_splits, resolve_repo

_COMMON = set(dir(builtins)) | set(keyword.kwlist) | {"self", "cls", "super"}
for _t in (str, list, dict, set, tuple, int, float, bytes, object, frozenset):
    _COMMON |= set(dir(_t))


def _library_members() -> Set[str]:
    import logging
    import os.path
    import pathlib
    names: Set[str] = set(dir(pathlib.Path)) | set(dir(os.path)) | set(dir(logging.Logger))
    for mod, attrs in (("numpy", ("ndarray",)), ("torch", ("Tensor",)), ("torch.nn", ("Module",))):
        try:
            m = __import__(mod, fromlist=["_"])
            names |= set(dir(m))
            for a in attrs:
                names |= set(dir(getattr(m, a)))
        except Exception:
            pass
    return names


_COMMON |= _library_members()
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
SKIP_LINE = re.compile(r"^\s*(def |class |async def |import |from |@)")
IMPORT_LINE = re.compile(r"^\s*(import |from \S+ import )")
ASSIGN_LHS = re.compile(r"\s*(=(?!=)|:[^=]*=(?!=)|[+\-*/|&]=)")

STATIC_CAPS = {"train": 300, "ir_val": 60, "ir_test": 60, "cr_val": 150, "cr_test": 150,
               "ood_test": 150}
MAX_PER_FILE = 4
MAX_ORACLE_CHARS = 6000


def shard_of_repo(digests_dir: Path) -> Dict[str, str]:
    """repo -> digest shard file name (same name under blobs/ and trees/)."""
    out = {}
    for f in sorted((digests_dir / "blobs").glob("*.parquet")):
        for r in set(pq.read_table(f, columns=["repo_id"])["repo_id"].to_pylist()):
            out[r] = f.name
    return out


def load_digests(digests_dir: Path, repos: Optional[Set[str]] = None, shard: Optional[str] = None):
    cols = ["repo_id", "blob_sha", "digest", "symbols"]
    flt = pads.field("repo_id").isin(sorted(repos)) if repos else None
    src = (lambda sub: str(digests_dir / sub / shard)) if shard else (lambda sub: str(digests_dir / sub))
    b = pads.dataset(src("blobs")).to_table(columns=cols, filter=flt)
    blobs = {}
    for r, s, d, sy in zip(*(b[c].to_pylist() for c in cols)):
        blobs[(r, s)] = (d, sy)
    tcols = ["repo_id", "commit_sha", "is_head", "path", "blob_sha"]
    t = pads.dataset(src("trees")).to_table(columns=tcols, filter=flt)
    trees: Dict[str, Dict[str, List[Tuple[str, str]]]] = defaultdict(lambda: defaultdict(list))
    heads: Dict[str, str] = {}
    for r, c, h, p, s in zip(*(t[x].to_pylist() for x in tcols)):
        trees[r][c].append((p, s))
        if h:
            heads[r] = c
    return blobs, trees, heads


def generic_names(digests_dir: Path, frac: float) -> Set[str]:
    """Names defined (module/class level) in more than ``frac`` of repositories."""
    b = pads.dataset(str(digests_dir / "blobs")).to_table(columns=["repo_id", "symbols"])
    per_repo: Dict[str, Set[str]] = defaultdict(set)
    for r, sy in zip(b["repo_id"].to_pylist(), b["symbols"].to_pylist()):
        for name, *_ in json.loads(sy):
            per_repo[r].add(name)
    cnt = Counter(n for names in per_repo.values() for n in names)
    thr = frac * max(len(per_repo), 1)
    return {n for n, c in cnt.items() if c > thr}


def file_split(repo_split: str, path: str) -> str:
    if repo_split != "train":
        return repo_split
    h = int(hashlib.md5(path.encode()).hexdigest()[:8], 16) % 10
    return "ir_val" if h == 0 else ("ir_test" if h == 1 else "train")


def module_names(path: str) -> List[str]:
    p = path[:-3] if path.endswith(".py") else path
    parts = p.split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    names = [".".join(parts)]
    for k in range(1, len(parts)):
        names.append(".".join(parts[k:]))
    return [n for n in names if n]


def imported_modules(src_prefix: str) -> Set[str]:
    mods = set()
    for m in re.finditer(r"^\s*(?:from\s+([\w.]+)\s+import|import\s+([\w.]+))", src_prefix, re.M):
        mods.add((m.group(1) or m.group(2)).lstrip("."))
    return mods


def build_index(files: List[Tuple[str, str]], blobs) -> Tuple[Dict[str, List[Tuple[str, str]]],
                                                                Dict[str, Set[str]], Dict[str, str]]:
    """name -> [(path, signature)], path -> names defined there, module -> path."""
    defs: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    local: Dict[str, Set[str]] = defaultdict(set)
    modmap: Dict[str, str] = {}
    for path, sha in files:
        entry = blobs.get(sha)
        if entry is None:
            continue
        for name, _kind, _q, _ln, sig in json.loads(entry[1]):
            defs[name].append((path, sig))
            local[path].add(name)
        for m in module_names(path):
            modmap.setdefault(m, path)
    return defs, local, modmap


def candidates_in_file(path: str, src: str, defs, local_names: Set[str], generic: Set[str],
                       qualifies, line_is_new=None) -> List[Tuple[int, int, str, str, str, bool]]:
    """[(lineno, col, identifier, prefix, target, name_imported)] for one file.

    ``name_imported``: the identifier occurs before the cursor, but only on import lines
    (the model sees the name, the call itself still needs the repo API).
    """
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return []
    lines = src.splitlines(keepends=True)
    offsets = [0]
    for ln in lines:
        offsets.append(offsets[-1] + len(ln))
    first_tok_on_line: Dict[int, Tuple[int, str]] = {}
    fstart = getattr(tokenize, "FSTRING_START", None)
    fend = getattr(tokenize, "FSTRING_END", None)
    fdepth, bdepth, at_stmt_start, skip_stmt = 0, 0, True, False
    for tok in toks:
        if tok.type in (tokenize.NEWLINE, tokenize.ENDMARKER):
            at_stmt_start, skip_stmt, bdepth = True, False, 0
            continue
        if tok.type == tokenize.OP and tok.string in "([{":
            bdepth += 1
        elif tok.type == tokenize.OP and tok.string in ")]}":
            bdepth = max(bdepth - 1, 0)
        if tok.type in (tokenize.NL, tokenize.COMMENT, tokenize.INDENT, tokenize.DEDENT):
            continue
        if at_stmt_start:
            at_stmt_start = False
            skip_stmt = tok.string in ("import", "from", "def", "class", "async", "@")
        if fstart is not None and tok.type == fstart:
            fdepth += 1
        elif fend is not None and tok.type == fend:
            fdepth -= 1
        if tok.type != tokenize.NAME or skip_stmt or fdepth > 0:
            continue
        name = tok.string
        (row, col) = tok.start
        if row in first_tok_on_line or row - 1 >= len(lines):
            continue
        if (len(name) < 4 or name in _COMMON or name in generic or name in local_names
                or name not in defs or not any(p != path for p, _ in defs[name])
                or not qualifies(name)):
            continue
        line = lines[row - 1]
        if SKIP_LINE.match(line) or (line_is_new is not None and not line_is_new(path, line)):
            continue
        if (bdepth == 0 and not line[:col].rstrip().endswith(".")
                and ASSIGN_LHS.match(line, col + len(name))):
            continue
        prefix = src[: offsets[row - 1] + col]
        imported = False
        for m in re.finditer(r"\b" + re.escape(name) + r"\b", prefix):
            ls = prefix.rfind("\n", 0, m.start()) + 1
            le = prefix.find("\n", m.start())
            if not IMPORT_LINE.match(prefix[ls: le if le >= 0 else len(prefix)]):
                break
            imported = True
        else:
            m = None
        if m is not None:
            continue
        target = line[col:].split("  #")[0].rstrip()
        if not (len(name) <= len(target) <= 160) or (imported and len(target) <= len(name) + 2):
            continue
        first_tok_on_line[row] = (col, name)
        yield (row, col, name, prefix, target, imported)


def oracle_context(name: str, cur_path: str, prefix: str, defs, files_by_path, blobs) -> Tuple[str, List[str]]:
    imported = imported_modules(prefix)
    paths = []
    for p, _sig in defs[name]:
        if p != cur_path and p not in paths:
            paths.append(p)
    paths.sort(key=lambda p: (not any(m in imported for m in module_names(p)), p))
    out, used = [], []
    budget = MAX_ORACLE_CHARS
    for p in paths[:2]:
        d = blobs.get(files_by_path[p])
        if d is None:
            continue
        txt = d[0][:budget]
        out.append(txt)
        used.append(p)
        budget -= len(txt)
        if budget <= 0:
            break
    return "\n\n".join(out), used


def _sig_map(files, blobs) -> Dict[str, Set[str]]:
    m: Dict[str, Set[str]] = defaultdict(set)
    for _p, sha in files:
        e = blobs.get(sha)
        if e:
            for name, _k, _q, _ln, sig in json.loads(e[1]):
                m[name].add(sig)
    return m


def build_for_commit(repo_id: str, repo: Path, commit: str, files, blobs, generic, rng,
                     split_of_file, cap_by_split: Dict[str, int], qualifies, extra: Dict,
                     line_is_new=None) -> List[dict]:
    defs, local, _ = build_index(files, blobs)
    files_by_path = {p: s for p, s in files}
    srcs = cat_blobs(repo, [s for _, s in files])
    per_split: Dict[str, list] = defaultdict(list)
    order = list(files)
    rng.shuffle(order)
    for path, sha in order:
        sp = split_of_file(path)
        if sp is None or len(per_split[sp]) >= cap_by_split.get(sp, 0):
            continue
        src = srcs.get(sha)
        if not src:
            continue
        cands = list(candidates_in_file(path, src, defs, local.get(path, set()), generic, qualifies,
                                        line_is_new))
        rng.shuffle(cands)
        for (row, col, name, prefix, target, imported) in cands[:MAX_PER_FILE]:
            oc, used = oracle_context(name, path, prefix, defs, files_by_path, blobs)
            per_split[sp].append({
                "repo_id": repo_id, "split": sp, "commit_sha": commit, "path": path,
                "lineno": row, "col": col, "identifier": name, "prefix": prefix,
                "target": target, "name_imported": imported,
                "oracle_context": oc, "oracle_paths": json.dumps(used),
                "is_test_file": ("test" in path.split("/")[-1] or "/tests/" in f"/{path}"),
                **extra,
            })
            if len(per_split[sp]) >= cap_by_split.get(sp, 0):
                break
    return [it for v in per_split.values() for it in v]


def process_repo_static(args) -> List[dict]:
    repo_id, repos_root, repo_split, digests_dir, shard, generic, seed = args
    blobs, trees, heads = load_digests(Path(digests_dir), {repo_id}, shard)
    if repo_id not in heads:
        return []
    head = heads[repo_id]
    files = trees[repo_id][head]
    blobs_by_sha = {s: v for (_r, s), v in blobs.items()}
    rng = random.Random(f"{seed}:{repo_id}")
    return build_for_commit(
        repo_id, resolve_repo(repos_root, repo_id), head, files, blobs_by_sha, generic, rng,
        split_of_file=lambda p: file_split(repo_split, p),
        cap_by_split=STATIC_CAPS, qualifies=lambda n: True,
        extra={"anchor_sha": head, "commit_index": -1, "changed_since_anchor": False})


def process_repo_evo(args) -> List[dict]:
    repo_id, repos_root, timeline, digests_dir, shard, generic, seed, n_commits = args
    blobs, trees, _heads = load_digests(Path(digests_dir), {repo_id}, shard)
    blobs_by_sha = {s: v for (_r, s), v in blobs.items()}
    if not timeline:
        return []
    # In-repo val/test items are anchored at the last train commit, so every target
    # depends on a change made after the training period.
    last_train = [sha for _i, sha, sp in timeline if sp == "train"]
    anchors = {sp: (last_train[-1] if sp in ("ir_val", "ir_test") and last_train
                    else timeline[0][1]) for _i, _s, sp in timeline}
    sig_cache: Dict[str, Optional[tuple]] = {}
    repo = resolve_repo(repos_root, repo_id)
    rng = random.Random(f"{seed}:{repo_id}")
    by_split: Dict[str, list] = defaultdict(list)
    for idx, sha, sp in timeline[1:]:
        by_split[sp].append((idx, sha))
    items = []
    for sp, commits in by_split.items():
        anchor_sha = anchors[sp]
        if anchor_sha not in sig_cache:
            af = trees[repo_id].get(anchor_sha)
            if af:
                srcs = cat_blobs(repo, [s for _p, s in af])
                lines_at = {p: {ln.strip() for ln in srcs.get(s, "").splitlines()} for p, s in af}
                sig_cache[anchor_sha] = (_sig_map(af, blobs_by_sha), lines_at)
            else:
                sig_cache[anchor_sha] = None
        if sig_cache[anchor_sha] is None:
            continue
        anchor_sigs, anchor_lines = sig_cache[anchor_sha]

        def line_is_new(path, line, al=anchor_lines):
            return line.strip() not in al.get(path, ())

        if len(commits) > n_commits:
            step = len(commits) / n_commits
            commits = [commits[int(k * step)] for k in range(n_commits)]
        for idx, sha in commits:
            files = trees[repo_id].get(sha)
            if not files:
                continue
            cur_sigs = _sig_map(files, blobs_by_sha)

            def changed(name, cur=cur_sigs, anc=anchor_sigs):
                return name not in anc or anc[name] != cur.get(name, set())

            items += build_for_commit(
                repo_id, repo, sha, files, blobs_by_sha, generic, rng,
                split_of_file=lambda p, s=sp: s, line_is_new=line_is_new,
                cap_by_split={sp: 12}, qualifies=changed,
                extra={"anchor_sha": anchor_sha, "commit_index": idx,
                       "changed_since_anchor": True})
    return items


def evo_timelines(parquets: List[Path]) -> Dict[str, List[Tuple[int, str, str]]]:
    """repo -> [(commit_index, sha, split)] where split is the T2 split name."""
    out: Dict[str, List[Tuple[int, str, str]]] = defaultdict(list)
    for p in parquets:
        suite = p.stem  # train / cr_val / cr_test / ood_test
        t = pads.dataset(str(p)).to_table(
            columns=["repo_id", "commit_sha", "commit_index", "in_repo_split"])
        for r, s, i, irs in zip(*(t[c].to_pylist() for c in
                                  ("repo_id", "commit_sha", "commit_index", "in_repo_split"))):
            if suite == "train":
                sp = {"train": "train", "val": "ir_val", "test": "ir_test"}.get(irs)
            else:
                sp = suite
            if sp:
                out[r].append((int(i), s, sp))
    return {r: sorted(v) for r, v in out.items()}


def write_items(items: List[dict], out: Path, tag: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if not items:
        print("[tasks] no items", flush=True)
        return
    keys = list(items[0].keys())
    pq.write_table(pa.table({k: [it[k] for it in items] for k in keys}),
                   out / f"{tag}.parquet", compression="zstd")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["static", "evo"], required=True)
    ap.add_argument("--digests-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--repos-root", nargs="+", default=DEFAULT_REPO_ROOTS)
    ap.add_argument("--splits-dir", default="/scratch/lhotsko/REPO_DATASET")
    ap.add_argument("--ood-jsonl", default="/scratch/lhotsko/REPO_DATASET/ood_repos_100.jsonl")
    ap.add_argument("--timeline-parquets", nargs="*", default=[])
    ap.add_argument("--evo-commits-per-split", type=int, default=16)
    ap.add_argument("--generic-repo-frac", type=float, default=0.05)
    ap.add_argument("--shard-i", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--limit-repos", type=int, default=0)
    ap.add_argument("--seed", type=int, default=3407)
    args = ap.parse_args()

    digests = Path(args.digests_dir)
    generic = generic_names(digests, args.generic_repo_frac)
    print(f"[tasks] {len(generic)} generic names excluded", flush=True)

    split_of_repo: Dict[str, str] = {}
    for s in ("train", "cr_val", "cr_test"):
        d = json.loads((Path(args.splits_dir) / f"{s}.json").read_text())
        for r in (d["repositories"] if isinstance(d, dict) and "repositories" in d else d):
            split_of_repo[r] = s
    for r in repo_ids_from_splits(Path(args.splits_dir), Path(args.ood_jsonl)):
        split_of_repo.setdefault(r, "ood_test")

    shard_map = shard_of_repo(digests)
    if args.mode == "static":
        repos = sorted(r for r in split_of_repo if r in shard_map)
    else:
        timelines = evo_timelines([Path(p) for p in args.timeline_parquets])
        repos = sorted(r for r in timelines if r in shard_map)
    if args.limit_repos:
        repos = repos[: args.limit_repos]
    repos = [r for i, r in enumerate(repos) if i % args.num_shards == args.shard_i]
    print(f"[tasks] mode={args.mode} shard {args.shard_i}/{args.num_shards}: {len(repos)} repos",
          flush=True)

    if args.mode == "static":
        jobs = [(r, args.repos_root, split_of_repo[r], str(digests), shard_map[r], generic,
                 args.seed) for r in repos]
        fn = process_repo_static
    else:
        jobs = [(r, args.repos_root, timelines[r], str(digests), shard_map[r], generic,
                 args.seed, args.evo_commits_per_split) for r in repos]
        fn = process_repo_evo
    items: List[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for k, res in enumerate(ex.map(fn, jobs, chunksize=1)):
            items += res
            if (k + 1) % 10 == 0:
                print(f"  {k + 1}/{len(jobs)} repos, {len(items)} items", flush=True)
    write_items(items, Path(args.out_dir), f"shard{args.shard_i}of{args.num_shards}")
    print(f"[tasks] wrote {len(items)} items; by split "
          f"{dict(Counter(it['split'] for it in items))}", flush=True)


if __name__ == "__main__":
    main()
