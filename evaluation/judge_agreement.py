#!/usr/bin/env python3
"""Judge reliability: agreement between judge runs + sanity-control scores.

  --pair LABEL A.jsonl B.jsonl   agreement on shared item_ids (test-retest,
                                 cross-model, old-vs-new rubric, judge-vs-human)
  --controls LABEL J.jsonl       mean scores on control items built by
                                 build_judge_controls.py (ctl_ref_* / ctl_wrong_*)

Inputs are raw judgment JSONLs from llm_judge_qa_batch.py fetch.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List


def _load(path: str) -> Dict[str, dict]:
    return {j["item_id"]: j for j in
            (json.loads(l) for l in Path(path).read_text(encoding="utf-8")
             .splitlines() if l.strip())}


def kappa(a: List[int], b: List[int], weighted: bool = False) -> float:
    labels = sorted(set(a) | set(b))
    if len(labels) < 2:
        return float("nan")
    idx = {l: i for i, l in enumerate(labels)}
    k = len(labels)
    n = len(a)
    obs = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b):
        obs[idx[x]][idx[y]] += 1 / n
    pa, pb = Counter(a), Counter(b)
    w = [[((i - j) ** 2 / (k - 1) ** 2) if weighted else float(i != j)
          for j in range(k)] for i in range(k)]
    do = sum(w[i][j] * obs[i][j] for i in range(k) for j in range(k))
    de = sum(w[i][j] * pa[labels[i]] / n * pb[labels[j]] / n
             for i in range(k) for j in range(k))
    return 1 - do / de if de else float("nan")


def pearson(x: List[float], y: List[float]) -> float:
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sx = sum((a - mx) ** 2 for a in x) ** 0.5
    sy = sum((b - my) ** 2 for b in y) ** 0.5
    if not sx or not sy:
        return float("nan")
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", nargs=3, action="append", default=[],
                    metavar=("LABEL", "A", "B"))
    ap.add_argument("--controls", nargs=2, action="append", default=[],
                    metavar=("LABEL", "JUDGE"))
    args = ap.parse_args()

    for label, pa, pb in args.pair:
        A, B = _load(pa), _load(pb)
        ids = sorted(set(A) & set(B))
        print(f"\n== {label}: {len(ids)} shared items ==")
        if not ids:
            continue
        for field in ("correctness", "grounding", "specificity",
                      "contradiction", "unsupported_specifics"):
            if not all(field in A[i] and field in B[i] for i in ids):
                continue
            a = [int(A[i][field]) for i in ids]
            b = [int(B[i][field]) for i in ids]
            agree = sum(x == y for x, y in zip(a, b)) / len(ids)
            line = (f"  {field:22s} exact={agree:.0%}  kappa={kappa(a, b):.3f}")
            if len(set(a) | set(b)) > 2:
                line += f"  weighted_kappa={kappa(a, b, weighted=True):.3f}"
            line += (f"  meanA={sum(a)/len(a):.3f} meanB={sum(b)/len(b):.3f}")
            print(line)
        if all("kp_recall" in A[i] and "kp_recall" in B[i] for i in ids):
            x = [A[i]["kp_recall"] for i in ids]
            y = [B[i]["kp_recall"] for i in ids]
            print(f"  {'kp_recall':22s} pearson={pearson(x, y):.3f}  "
                  f"meanA={sum(x)/len(x):.3f} meanB={sum(y)/len(y):.3f}")

    for label, pj in args.controls:
        J = _load(pj)
        groups: Dict[str, List[dict]] = defaultdict(list)
        for iid, j in J.items():
            g = ("reference" if iid.startswith("ctl_ref_") else
                 "wrong_commit" if iid.startswith("ctl_wrong_") else "other")
            groups[g].append(j)
        print(f"\n== controls: {label} ==")
        for g in ("reference", "wrong_commit", "other"):
            js = groups.get(g)
            if not js:
                continue
            c = [j["correctness"] for j in js]
            line = (f"  {g:13s} n={len(js)}  mean correctness={sum(c)/len(c):.3f}"
                    f"  %>=1={sum(x >= 1 for x in c)/len(c):.0%}"
                    f"  %=2={c.count(2)/len(c):.0%}")
            if "grounding" in js[0]:
                line += f"  grounding={sum(j['grounding'] for j in js)/len(js):.0%}"
            if "kp_recall" in js[0]:
                line += f"  kp_recall={sum(j['kp_recall'] for j in js)/len(js):.3f}"
            print(line)


if __name__ == "__main__":
    main()
