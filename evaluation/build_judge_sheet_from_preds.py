#!/usr/bin/env python3
"""Build LLM-judge inputs from full-suite eval prediction JSONLs.

``run_code2lora_gru_v2_eval.py --predictions-out`` writes one JSONL per shard/suite
with (repo_id, commit_sha, prefix, target, prediction, ...). This script merges
those files and emits:

  * ``<out-prefix>.csv``  — schema for ``llm_judge_qa.py`` / batch judge ``--sheet``
  * ``<out-prefix>.jsonl`` — same rows for ``llm_judge_qa_batch.py --records``
  * ``<out-prefix>_meta.jsonl`` — suite/category for aggregation (optional)

Usage:
  python evaluation/build_judge_sheet_from_preds.py \\
      --preds evaluation_outputs/c2l_joint/cr_test_preds.jsonl \\
              evaluation_outputs/c2l_joint/ir_test_preds.jsonl \\
      --qnas-dir /scratch/lhotsko/REPO_DATASET/qna_qa_hf_v2 \\
      --out-prefix Code2LoRADemo/human_eval/full_eval/joint_qa
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import pyarrow.parquet as pq


def _category_map(qnas_dir: Path, suites: Iterable[str]) -> Dict[Tuple[str, str, str], str]:
    m: Dict[Tuple[str, str, str], str] = {}
    for suite in suites:
        p = qnas_dir / "qna" / f"{suite}.parquet"
        if not p.is_file():
            continue
        tbl = pq.read_table(p, columns=["repo_id", "commit_sha", "prefix", "category"])
        for r in tbl.to_pylist():
            m[(r["repo_id"], r["commit_sha"], r["prefix"])] = r.get("category") or ""
    return m


def _suite_from_path(path: Path) -> str:
    name = path.stem.lower()
    for s in ("cr_test", "ir_test", "cr_val", "ir_val"):
        if s in name:
            return s
    return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", nargs="+", required=True,
                    help="One or more predictions JSONL paths")
    ap.add_argument("--out-prefix", required=True,
                    help="Output path prefix (writes .csv, .jsonl, _meta.jsonl)")
    ap.add_argument("--qnas-dir", default=None,
                    help="If set, join category from qna/{suite}.parquet")
    ap.add_argument("--arm", default="eval",
                    help="Prefix for item_id ({arm}_{i:07d})")
    args = ap.parse_args()

    rows: List[dict] = []
    seen: set = set()
    for pred_path in args.preds:
        p = Path(pred_path)
        if not p.is_file():
            raise SystemExit(f"missing predictions file: {p}")
        suite = _suite_from_path(p)
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r.get("repo_id"), r.get("commit_sha"), r.get("prefix"))
            if key in seen:
                continue
            seen.add(key)
            pred = (r.get("prediction") or "").strip()
            if not pred:
                continue
            rows.append({
                "repo_id": r["repo_id"],
                "commit_sha": r["commit_sha"],
                "suite": suite,
                "question": r["prefix"],
                "reference_answer": r["target"],
                "model_answer": pred,
            })

    rows.sort(key=lambda x: (x["suite"], x["repo_id"], x["commit_sha"], x["question"]))

    cat_map: Dict[Tuple[str, str, str], str] = {}
    if args.qnas_dir:
        suites = {r["suite"] for r in rows if r["suite"] != "unknown"}
        cat_map = _category_map(Path(args.qnas_dir), suites)

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    sheet = out_prefix.with_suffix(".csv")
    records = out_prefix.with_suffix(".jsonl")
    meta = Path(str(out_prefix) + "_meta.jsonl")

    with sheet.open("w", newline="", encoding="utf-8") as sf, \
            records.open("w", encoding="utf-8") as rf, \
            meta.open("w", encoding="utf-8") as mf:
        w = csv.writer(sf)
        w.writerow([
            "item_id", "repo", "question", "reference_answer", "model_answer",
            "correctness (2=correct, 1=partially, 0=incorrect)",
            "grounding (1=repo-specific, 0=generic/hallucinated)", "notes",
        ])
        for i, r in enumerate(rows, 1):
            iid = f"{args.arm}_{i:07d}"
            w.writerow([
                iid, r["repo_id"], r["question"].strip(),
                r["reference_answer"].strip(), r["model_answer"].strip(),
                "", "", "",
            ])
            rf.write(json.dumps({
                "item_id": iid,
                "repo_id": r["repo_id"],
                "prefix": r["question"],
                "target": r["reference_answer"],
                "prediction": r["model_answer"],
            }) + "\n")
            mf.write(json.dumps({
                "item_id": iid,
                "suite": r["suite"],
                "repo_id": r["repo_id"],
                "commit_sha": r["commit_sha"],
                "category": cat_map.get(
                    (r["repo_id"], r["commit_sha"], r["question"]), ""),
            }) + "\n")

    by_suite: Dict[str, int] = {}
    for r in rows:
        by_suite[r["suite"]] = by_suite.get(r["suite"], 0) + 1
    print(f"[done] {len(rows)} items with non-empty predictions")
    for s, n in sorted(by_suite.items()):
        print(f"  {s}: {n}")
    print(f"  sheet   -> {sheet}")
    print(f"  records -> {records}")
    print(f"  meta    -> {meta}")


if __name__ == "__main__":
    main()
