#!/usr/bin/env python3
"""Stage A: turn eval prediction JSONLs into judge sheets (one per arm).

Reads preds_{arm}_{suite}.jsonl (written by run_code2lora_gru_v2_eval.py), and
emits, per arm, a CSV in the exact schema evaluation/llm_judge_qa.py expects
plus a meta JSONL (item_id -> repo_id, commit_sha, suite, category) so the
report can break results down. Category is joined back from the qna parquet.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import pyarrow.parquet as pq

STAGEA = Path(__file__).resolve().parents[1] / "Code2LoRADemo" / "human_eval" / "stageA"
SUITES = ["cr_test", "ir_test"]


def _category_map(qnas_dir: Path) -> dict:
    """ (repo_id, commit_sha, prefix) -> category, from the qna parquets. """
    m = {}
    for suite in SUITES:
        p = qnas_dir / "qna" / f"{suite}.parquet"
        if not p.is_file():
            continue
        tbl = pq.read_table(p, columns=["repo_id", "commit_sha", "prefix",
                                        "category"])
        for r in tbl.to_pylist():
            m[(r["repo_id"], r["commit_sha"], r["prefix"])] = r["category"]
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True,
                    help="arm name; reads preds_{arm}_{suite}.jsonl")
    ap.add_argument("--qnas-dir", required=True)
    args = ap.parse_args()

    cat = _category_map(Path(args.qnas_dir))
    rows = []
    for suite in SUITES:
        p = STAGEA / f"preds_{args.arm}_{suite}.jsonl"
        if not p.is_file():
            print(f"[warn] missing {p}")
            continue
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            rows.append({
                "repo_id": r["repo_id"],
                "commit_sha": r["commit_sha"],
                "suite": suite,
                "question": r["prefix"],
                "reference_answer": r["target"],
                "model_answer": r.get("prediction", ""),
            })

    sheet = STAGEA / f"qa_sheet_{args.arm}.csv"
    meta = STAGEA / f"qa_meta_{args.arm}.jsonl"
    with sheet.open("w", newline="") as f, meta.open("w") as mf:
        w = csv.writer(f)
        w.writerow(["item_id", "repo", "question", "reference_answer",
                    "model_answer",
                    "correctness (2=correct, 1=partially, 0=incorrect)",
                    "grounding (1=repo-specific, 0=generic/hallucinated)",
                    "notes"])
        for i, r in enumerate(rows, 1):
            iid = f"{args.arm}_{i:04d}"
            w.writerow([iid, r["repo_id"], r["question"].strip(),
                        r["reference_answer"].strip(),
                        r["model_answer"].strip(), "", "", ""])
            mf.write(json.dumps({
                "item_id": iid, "arm": args.arm, "suite": r["suite"],
                "repo_id": r["repo_id"], "commit_sha": r["commit_sha"],
                "category": cat.get((r["repo_id"], r["commit_sha"],
                                     r["question"]), ""),
            }) + "\n")
    print(f"[{args.arm}] wrote {len(rows)} items -> {sheet}")
    print(f"[{args.arm}] meta -> {meta}")


if __name__ == "__main__":
    main()
