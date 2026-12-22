#!/usr/bin/env python3
"""Aggregate the secondary QA-judge analyses into one report.

Combines three judge outputs on the 100-item human-eval sample:
  * correctness (0/1/2)  -- existing primary judge (qa_llm_judge_gpt54.jsonl)
  * answerability (0/1)  -- can the question be answered WITHOUT the commit
                            diff? (evaluation/llm_judge_qa_batch.py --rubric
                            answerability)
  * quality (1-10)       -- paper-style reference-guided grading
                            (--rubric quality)

and reports:
  1. Answerability: percent answerable; correctness mean on the answerable vs
     unanswerable subset (the "fair denominator").
  2. Quality: mean + bucket distribution + grounding; Spearman vs automatic
     qa_quality (ROUGE+F1) from the hidden key.
  3. Per-category breakdown (category reconstructed deterministically from the
     scored records via create_dataset.generate_qna_batch._select_categories).

Read-only. Prints to stdout and writes a Markdown report.

Usage:
  python evaluation/analyze_qa_judge.py            # defaults below
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from create_dataset.generate_qna_batch import _select_categories, CATEGORIES  # noqa: E402

HE = "Code2LoRADemo/human_eval"
DEF_RECORDS = ("/scratch/lhotsko/TRAINING_CHECKPOINTS/CODE2LORA_GRU_EVAL_V2/"
               "c2l_evo_mt_demo_selection/records_qa_scored.jsonl")


def _norm(s: str) -> str:
    return " ".join((s or "").split()).strip()


def _load_jsonl(path: Path) -> List[dict]:
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def _spearman(xs: List[float], ys: List[float]) -> Optional[float]:
    """Spearman rho via Pearson on ranks (average ties). None if degenerate."""
    n = len(xs)
    if n < 3:
        return None

    def ranks(vals: List[float]) -> List[float]:
        order = sorted(range(n), key=lambda i: vals[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = sum((a - mx) ** 2 for a in rx) ** 0.5
    dy = sum((b - my) ** 2 for b in ry) ** 0.5
    if dx == 0 or dy == 0:
        return None
    return num / (dx * dy)


def _category_lookup(records_path: Path) -> Dict[str, Dict[str, str]]:
    """repo_id -> {normalized question -> category}, from the scored records."""
    rows = _load_jsonl(records_path)
    if not rows:
        return {}
    groups: Dict[tuple, List[dict]] = collections.defaultdict(list)
    for r in rows:
        groups[(r.get("repo_id"), r.get("commit_sha"))].append(r)
    for g in groups.values():
        cats = _select_categories(len(g))
        for r in g:
            pos = r.get("qna_pos")
            r["_cat"] = cats[pos] if isinstance(pos, int) and pos < len(cats) else "UNK"
    lut: Dict[str, Dict[str, str]] = collections.defaultdict(dict)
    for r in rows:
        lut[r.get("repo_id")][_norm(r.get("prefix", ""))] = r["_cat"]
    return lut


def _fmt_pct(x: int, n: int) -> str:
    return f"{x}/{n} ({x/n:.0%})" if n else "0/0"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", default=f"{HE}/qa_human_eval_sample.csv")
    ap.add_argument("--correctness", default=f"{HE}/qa_llm_judge_gpt54.jsonl")
    ap.add_argument("--answerability",
                    default=f"{HE}/qa_llm_judge_answerability_gpt54mini.jsonl")
    ap.add_argument("--quality",
                    default=f"{HE}/qa_llm_judge_quality_gpt54mini.jsonl")
    ap.add_argument("--key", default=f"{HE}/qa_human_eval_key.jsonl")
    ap.add_argument("--records", default=DEF_RECORDS)
    ap.add_argument("--out", default=f"{HE}/qa_secondary_report.md")
    args = ap.parse_args()

    # --- load everything -------------------------------------------------- #
    sheet_rows = {}
    with open(args.sheet, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sheet_rows[row["item_id"]] = {"repo": row.get("repo", ""),
                                          "question": row.get("question", "")}
    corr = {j["item_id"]: j["correctness"] for j in _load_jsonl(Path(args.correctness))}
    ans = {j["item_id"]: j["answerable"] for j in _load_jsonl(Path(args.answerability))}
    qual = {j["item_id"]: j["quality"] for j in _load_jsonl(Path(args.quality))}
    qual_g = {j["item_id"]: j["grounding"] for j in _load_jsonl(Path(args.quality))}
    key = {j["item_id"]: j for j in _load_jsonl(Path(args.key))}

    lut = _category_lookup(Path(args.records))
    cat_of: Dict[str, str] = {}
    for iid, sr in sheet_rows.items():
        cat_of[iid] = lut.get(sr["repo"], {}).get(_norm(sr["question"]), "UNK")

    out: List[str] = []

    def emit(line: str = "") -> None:
        print(line)
        out.append(line)

    emit("# QA judge: secondary analyses")
    emit()
    emit(f"- items in sample: {len(sheet_rows)}")
    emit(f"- correctness judgments: {len(corr)}  "
         f"answerability: {len(ans)}  quality: {len(qual)}")
    emit()

    # --- 1. answerability + fair-denominator correctness ------------------ #
    emit("## 1. Answerability (can the question be answered without the diff?)")
    emit()
    if ans:
        n = len(ans)
        yes = sum(ans.values())
        emit(f"- answerable without diff: {_fmt_pct(yes, n)}")
        emit(f"- requires the specific diff: {_fmt_pct(n - yes, n)}")
        emit()
        shared = [i for i in ans if i in corr]
        a_sub = [corr[i] for i in shared if ans[i] == 1]
        u_sub = [corr[i] for i in shared if ans[i] == 0]
        emit("Correctness (0/1/2, primary judge) by answerability:")
        emit()
        emit("| subset | n | mean correctness |")
        emit("|---|---|---|")
        emit(f"| all | {len(shared)} | "
             f"{statistics.mean([corr[i] for i in shared]):.3f} |"
             if shared else "| all | 0 | - |")
        emit(f"| answerable (no-diff) | {len(a_sub)} | "
             f"{statistics.mean(a_sub):.3f} |" if a_sub else
             "| answerable (no-diff) | 0 | - |")
        emit(f"| requires-diff | {len(u_sub)} | "
             f"{statistics.mean(u_sub):.3f} |" if u_sub else
             "| requires-diff | 0 | - |")
    else:
        emit("_answerability judgments not found; run --rubric answerability._")
    emit()

    # --- 2. graded quality ------------------------------------------------ #
    emit("## 2. Graded quality (1-10, reference-guided)")
    emit()
    if qual:
        qs = list(qual.values())
        n = len(qs)
        buckets = collections.OrderedDict((k, 0) for k in
                                          ("1-2", "3-4", "5-6", "7-8", "9-10"))
        for q in qs:
            b = ("1-2" if q <= 2 else "3-4" if q <= 4 else "5-6" if q <= 6
                 else "7-8" if q <= 8 else "9-10")
            buckets[b] += 1
        emit(f"- mean quality: {statistics.mean(qs):.2f}  (median "
             f"{statistics.median(qs):.1f}, n={n})")
        emit(f"- distribution: " + ", ".join(f"{k}:{v}" for k, v in buckets.items()))
        g = [qual_g[i] for i in qual_g]
        emit(f"- grounding (repo-specific): {_fmt_pct(sum(g), len(g))}")
        # Spearman vs automatic qa_quality
        pair = [(qual[i], key[i]["qa_quality"]) for i in qual
                if i in key and key[i].get("qa_quality") is not None]
        if len(pair) >= 3:
            rho = _spearman([p[0] for p in pair], [p[1] for p in pair])
            if rho is not None:
                emit(f"- Spearman(quality, automatic qa_quality): {rho:.2f} "
                     f"(n={len(pair)})")
    else:
        emit("_quality judgments not found; run --rubric quality._")
    emit()

    # --- 3. per-category breakdown ---------------------------------------- #
    emit("## 3. Per-category breakdown")
    emit()
    emit("| category | n | mean correctness | mean quality | answerable% |")
    emit("|---|---|---|---|---|")
    order = CATEGORIES + ["UNK"]
    cats_present = [c for c in order if any(cat_of.get(i) == c for i in sheet_rows)]
    for c in cats_present:
        ids = [i for i in sheet_rows if cat_of.get(i) == c]
        cc = [corr[i] for i in ids if i in corr]
        qq = [qual[i] for i in ids if i in qual]
        aa = [ans[i] for i in ids if i in ans]
        mc = f"{statistics.mean(cc):.2f}" if cc else "-"
        mq = f"{statistics.mean(qq):.2f}" if qq else "-"
        ap_ = f"{sum(aa)/len(aa):.0%}" if aa else "-"
        emit(f"| {c} | {len(ids)} | {mc} | {mq} | {ap_} |")
    emit()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"\n[report] wrote {args.out}")


if __name__ == "__main__":
    main()
