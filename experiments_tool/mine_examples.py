"""Mine qualitative win-cases: C2L correct where pretrained AND RAG both fail.

Uses the existing per-example benchmark predictions in $SCRATCH/BASELINES and
re-joins them to the cr_test prefixes so each case can be shown in the paper
with its real context. Alignment is done per repository (preserving order)
rather than by global index, so it is robust to whole-repo skips in any run.

Ranked to favour cases that genuinely need repository knowledge:
  * the target does NOT appear verbatim in the prefix (cannot be copied),
  * the target references a symbol/attribute (not a bare literal),
  * the prefix tail is short enough to display.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import OrderedDict, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluation.data_utils import load_split

BASE = Path(os.environ.get("SCRATCH", "")) / "BASELINES"


def group_by_repo(seq, key):
    out = OrderedDict()
    for x in seq:
        out.setdefault(key(x), []).append(x)
    return out


def load_entries(name):
    p = BASE / name
    d = json.loads(p.read_text())
    return d["entries"], d.get("exact_match_pct")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits-dir", default=str(Path(os.environ.get("SCRATCH", "")) / "REPO_DATASET"))
    ap.add_argument("--split", default="cr_test")
    ap.add_argument("--c2l", default="hypernet_no_oracle_cr_test.json")
    ap.add_argument("--base", default="pretrained_cr_test.json")
    ap.add_argument("--rag", default="rag_top3_cr_test.json")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    items = load_split(Path(args.splits_dir), args.split)
    print(f"cr_test items: {len(items)}")
    e_c2l, pct_c2l = load_entries(args.c2l)
    e_base, pct_base = load_entries(args.base)
    e_rag, pct_rag = load_entries(args.rag)
    print(f"entries  c2l={len(e_c2l)} ({pct_c2l:.1f}%)  "
          f"base={len(e_base)} ({pct_base:.1f}%)  rag={len(e_rag)} ({pct_rag:.1f}%)")

    g_items = group_by_repo(items, lambda x: x["repo"])
    g_c2l = group_by_repo(e_c2l, lambda x: x["repo"])
    g_base = group_by_repo(e_base, lambda x: x["repo"])
    g_rag = group_by_repo(e_rag, lambda x: x["repo"])

    ident = re.compile(r"[A-Za-z_]\w*\s*[.(\[]|[A-Za-z_]\w*\.")
    cands = []
    aligned_repos = 0
    for repo, its in g_items.items():
        if repo not in g_c2l or repo not in g_base or repo not in g_rag:
            continue
        a, b, c = g_c2l[repo], g_base[repo], g_rag[repo]
        if not (len(its) == len(a) == len(b) == len(c)):
            continue
        aligned_repos += 1
        for it, ea, eb, ec in zip(its, a, b, c):
            if not (ea["exact_match"] and not eb["exact_match"] and not ec["exact_match"]):
                continue
            tgt = (it["target"] or "").strip()
            pfx = it["prefix"] or ""
            if not tgt or len(tgt) > 45:
                continue
            copyable = tgt in pfx
            symbolic = bool(ident.search(tgt))
            lines = [l for l in pfx.rstrip().splitlines() if l.strip()]
            tail = lines[-1][-100:] if lines else ""
            score = (0 if copyable else 2) + (1 if symbolic else 0) + \
                    (1 if 4 <= len(tgt) <= 30 else 0)
            cands.append({
                "score": score, "repo": repo, "copyable": copyable,
                "symbolic": symbolic,
                "prefix_tail": " / ".join(l.strip()[:70] for l in lines[-2:]),
                "call_line": tail.strip(),
                "target": tgt,
                "c2l": ea["got"], "base": eb["got"], "rag": ec["got"],
            })

    cands.sort(key=lambda x: -x["score"])
    print(f"aligned repos: {aligned_repos}   win-cases (C2L right, base+RAG wrong): {len(cands)}")
    print(f"  of which NOT copyable from prefix: {sum(1 for c in cands if not c['copyable'])}")

    print("\n================ TOP CANDIDATES ================")
    for i, c in enumerate(cands[:args.top], 1):
        print(f"\n[{i}] {c['repo']}  (copyable={c['copyable']}, symbolic={c['symbolic']})")
        print(f"    context: ...{c['call_line']}")
        print(f"    target : {c['target']!r}")
        print(f"    C2L    : {c['c2l']!r}   <-- correct")
        print(f"    base   : {c['base']!r}")
        print(f"    RAG(3) : {c['rag']!r}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(
            {"n_wincases": len(cands), "candidates": cands}, indent=2))
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
