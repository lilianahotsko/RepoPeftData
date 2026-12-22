#!/usr/bin/env python3
"""Aggregate full-set LLM-judge outputs with repo-clustered bootstrap CIs.

Works with any rubric output of llm_judge_qa_batch.py (correctness or keypoint);
metrics are reported for whichever fields are present.

Each --arm takes: LABEL JUDGE_JSONL RECORDS_JSONL META_JSONL
  JUDGE_JSONL   raw judgments written by `llm_judge_qa_batch.py fetch`
  RECORDS_JSONL the --records file that was judged (item_id, repo_id, prefix)
  META_JSONL    item_id -> suite / commit_sha / category ('-' if absent)

--pair A B reports the paired difference A - B on items present in both arms,
matched by (repo_id, commit_sha, question).

Usage:
  python evaluation/analyze_qa_judge_full.py \\
      --arm joint   J/judge_out_kp.jsonl J/judge_in.jsonl J/judge_in_meta.jsonl \\
      --arm concept C/judge_out_kp.jsonl C/judge_in.jsonl C/judge_in_meta.jsonl \\
      --pair concept joint --out report.md
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

METRICS: List[Tuple[str, str, Callable[[dict], Optional[float]]]] = [
    ("correctness", "mean correctness (0-2)",
     lambda j: j.get("correctness")),
    ("correct_any", "% correctness >= 1",
     lambda j: None if j.get("correctness") is None
     else float(j["correctness"] >= 1)),
    ("correct_full", "% correctness = 2",
     lambda j: None if j.get("correctness") is None
     else float(j["correctness"] == 2)),
    ("kp_recall", "key-point recall", lambda j: j.get("kp_recall")),
    ("grounding", "grounding (old rubric)", lambda j: j.get("grounding")),
    ("contradiction", "% contradiction", lambda j: j.get("contradiction")),
    ("hallucination", "% hallucination",
     lambda j: None if "contradiction" not in j
     else float(j["contradiction"] == 1 or j["unsupported_specifics"] == 2)),
    ("generic", "% generic (specificity 0)",
     lambda j: None if "specificity" not in j
     else float(j["specificity"] == 0)),
    ("concrete", "% concrete (specificity 2)",
     lambda j: None if "specificity" not in j
     else float(j["specificity"] == 2)),
]
PCT = {"correct_any", "correct_full", "grounding", "contradiction",
       "hallucination", "generic", "concrete"}


def _load_jsonl(path: str) -> List[dict]:
    if path == "-" or not Path(path).is_file():
        return []
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8")
            .splitlines() if l.strip()]


def load_arm(judge_p: str, records_p: str, meta_p: str) -> List[dict]:
    recs = {r["item_id"]: r for r in _load_jsonl(records_p)}
    meta = {m["item_id"]: m for m in _load_jsonl(meta_p)}
    rows = []
    for j in _load_jsonl(judge_p):
        iid = j["item_id"]
        r, m = recs.get(iid, {}), meta.get(iid, {})
        rows.append({
            **j,
            "repo_id": r.get("repo_id") or m.get("repo_id", ""),
            "commit_sha": m.get("commit_sha") or r.get("commit_sha", ""),
            "question": r.get("prefix", ""),
            "suite": m.get("suite") or r.get("suite", ""),
            "category": m.get("category", "") or r.get("control", ""),
        })
    return rows


def clustered_ci(rows: List[dict], fn, n_boot: int, rng: random.Random
                 ) -> Optional[Tuple[float, float, float, int]]:
    by_repo: Dict[str, List[float]] = defaultdict(list)
    for r in rows:
        v = fn(r)
        if v is not None:
            by_repo[r["repo_id"]].append(float(v))
    if not by_repo:
        return None
    sums = [(sum(v), len(v)) for v in by_repo.values()]
    tot = sum(s for s, _ in sums) / sum(n for _, n in sums)
    k = len(sums)
    boots = []
    for _ in range(n_boot):
        s = n = 0.0
        for _ in range(k):
            a, b = sums[rng.randrange(k)]
            s += a
            n += b
        boots.append(s / n)
    boots.sort()
    return tot, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1], \
        sum(n for _, n in sums)


def paired(rows_a: List[dict], rows_b: List[dict], fn, n_boot: int,
           rng: random.Random):
    key = lambda r: (r["repo_id"], r["commit_sha"], r["question"])
    b_map = {key(r): r for r in rows_b}
    by_repo: Dict[str, List[float]] = defaultdict(list)
    for r in rows_a:
        o = b_map.get(key(r))
        if o is None:
            continue
        va, vb = fn(r), fn(o)
        if va is None or vb is None:
            continue
        by_repo[r["repo_id"]].append(float(va) - float(vb))
    if not by_repo:
        return None
    sums = [(sum(v), len(v)) for v in by_repo.values()]
    n_items = sum(n for _, n in sums)
    diff = sum(s for s, _ in sums) / n_items
    k = len(sums)
    boots = []
    for _ in range(n_boot):
        s = n = 0.0
        for _ in range(k):
            a, b = sums[rng.randrange(k)]
            s += a
            n += b
        boots.append(s / n)
    boots.sort()
    p_le0 = sum(1 for x in boots if x <= 0) / n_boot
    p_ge0 = sum(1 for x in boots if x >= 0) / n_boot
    p_two = min(1.0, 2 * min(p_le0, p_ge0))
    return diff, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1], \
        n_items, p_two


def _fmt(name: str, x: float) -> str:
    return f"{100 * x:.1f}%" if name in PCT else f"{x:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", nargs=4, action="append", required=True,
                    metavar=("LABEL", "JUDGE", "RECORDS", "META"))
    ap.add_argument("--pair", nargs=2, action="append", default=[],
                    metavar=("A", "B"))
    ap.add_argument("--by", nargs="*", default=["suite", "category"],
                    help="breakdown fields")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    arms = {lab: load_arm(j, r, m) for lab, j, r, m in args.arm}
    lines: List[str] = []

    def p(s: str = "") -> None:
        print(s)
        lines.append(s)

    p("# QA LLM-judge report (repo-clustered bootstrap 95% CI)")
    p()
    for lab, rows in arms.items():
        n_repo = len({r["repo_id"] for r in rows})
        p(f"## {lab}  (n={len(rows)} items, {n_repo} repos)")
        p()
        p("| metric | value | 95% CI |")
        p("|---|---|---|")
        for name, desc, fn in METRICS:
            res = clustered_ci(rows, fn, args.bootstrap, rng)
            if res is None:
                continue
            v, lo, hi, _ = res
            p(f"| {desc} | {_fmt(name, v)} | [{_fmt(name, lo)}, "
              f"{_fmt(name, hi)}] |")
        p()
        for field in args.by:
            groups: Dict[str, List[dict]] = defaultdict(list)
            for r in rows:
                groups[r.get(field) or "?"].append(r)
            if len(groups) <= 1:
                continue
            p(f"By {field}:")
            p()
            p("| " + field + " | n | mean correctness | 95% CI |")
            p("|---|---|---|---|")
            for g in sorted(groups):
                res = clustered_ci(groups[g], METRICS[0][2], args.bootstrap, rng)
                if res is None:
                    continue
                v, lo, hi, n = res
                p(f"| {g} | {n} | {v:.3f} | [{lo:.3f}, {hi:.3f}] |")
            p()

    for a, b in args.pair:
        if a not in arms or b not in arms:
            p(f"[skip pair {a} vs {b}: unknown arm]")
            continue
        p(f"## Paired: {a} - {b}")
        p()
        p("| metric | diff | 95% CI | n items | p (two-sided) |")
        p("|---|---|---|---|---|")
        for name, desc, fn in METRICS:
            res = paired(arms[a], arms[b], fn, args.bootstrap, rng)
            if res is None:
                continue
            d, lo, hi, n, pv = res
            sign = "+" if d >= 0 else ""
            p(f"| {desc} | {sign}{_fmt(name, d)} | [{_fmt(name, lo)}, "
              f"{_fmt(name, hi)}] | {n} | {pv:.4f} |")
        p()

    if args.out:
        Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
