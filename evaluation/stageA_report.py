#!/usr/bin/env python3
"""Stage A: compare probe (conceptual QA) vs baseline (verbatim QA).

Same checkpoint, same 99 sample commits -> the only difference is question
framing. Joins the judge JSONLs (correctness 0/1/2 + grounding 0/1) with the
per-arm meta (suite, category) and prints + writes a side-by-side report.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

STAGEA = Path(__file__).resolve().parents[1] / "Code2LoRADemo" / "human_eval" / "stageA"
ARMS = ["baseline", "probe"]


def _load(arm: str):
    judge = {}
    jp = STAGEA / f"qa_judge_{arm}.jsonl"
    for line in jp.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        judge[r["item_id"]] = r
    meta = {}
    mp = STAGEA / f"qa_meta_{arm}.jsonl"
    for line in mp.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        meta[r["item_id"]] = r
    rows = []
    for iid, j in judge.items():
        m = meta.get(iid, {})
        rows.append({**j, **m})
    return rows


def _summ(rows):
    n = len(rows)
    if n == 0:
        return {"n": 0}
    corr = [r["correctness"] for r in rows]
    grnd = [r["grounding"] for r in rows]
    return {
        "n": n,
        "mean_correctness": sum(corr) / n,
        "pct2": corr.count(2) / n,
        "pct1": corr.count(1) / n,
        "pct0": corr.count(0) / n,
        "grounding": sum(grnd) / n,
    }


def main() -> None:
    data = {arm: _load(arm) for arm in ARMS}
    lines = []
    def p(s=""):
        print(s)
        lines.append(s)

    p("# Stage A probe: conceptual vs verbatim QA (same checkpoint, same commits)")
    p()
    p("Checkpoint: c2l_evo_multitask_joint/gru_head.best.pt (NO retraining).")
    p("Judge: gpt-5.4-mini, correctness 0/1/2 + grounding 0/1.")
    p()
    p("## Overall")
    p()
    p("| arm | n | mean correctness | %correct(2) | %partial(1) | %incorrect(0) | grounding% |")
    p("|---|---|---|---|---|---|---|")
    for arm in ARMS:
        s = _summ(data[arm])
        if s["n"] == 0:
            p(f"| {arm} | 0 | - | - | - | - | - |")
            continue
        p(f"| {arm} | {s['n']} | {s['mean_correctness']:.3f} | "
          f"{s['pct2']:.0%} | {s['pct1']:.0%} | {s['pct0']:.0%} | "
          f"{s['grounding']:.0%} |")
    p()
    # Delta
    sb, sp = _summ(data["baseline"]), _summ(data["probe"])
    if sb.get("n") and sp.get("n"):
        p(f"**Delta (probe - baseline): mean correctness "
          f"{sp['mean_correctness'] - sb['mean_correctness']:+.3f}, "
          f"grounding {sp['grounding'] - sb['grounding']:+.0%}**")
        p()

    p("## By suite")
    p()
    p("| arm | suite | n | mean correctness | grounding% |")
    p("|---|---|---|---|---|")
    for arm in ARMS:
        by = defaultdict(list)
        for r in data[arm]:
            by[r.get("suite", "?")].append(r)
        for suite in sorted(by):
            s = _summ(by[suite])
            p(f"| {arm} | {suite} | {s['n']} | {s['mean_correctness']:.3f} | "
              f"{s['grounding']:.0%} |")
    p()

    p("## Probe: by conceptual category")
    p()
    p("| category | n | mean correctness | grounding% |")
    p("|---|---|---|---|")
    by = defaultdict(list)
    for r in data["probe"]:
        by[r.get("category", "?")].append(r)
    for c in sorted(by):
        s = _summ(by[c])
        p(f"| {c} | {s['n']} | {s['mean_correctness']:.3f} | {s['grounding']:.0%} |")

    out = STAGEA / "stageA_report.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
