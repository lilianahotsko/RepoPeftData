#!/usr/bin/env python3
"""Static-track EM by target length (characters) for the methods of the
local-solvability table, with the calibrated context baselines
(RAG = repo-FIM layout + sentinel ban, DRC = plain prepend + sentinel ban).

Every method is paired per instance to Code2LoRA-Static by (repo, expected);
bins follow analysis/rebuttal/reanalysis.py ([0,3), [3,6), [6,10), [10,20),
[20, inf) characters). Writes outputs/target_length_calibrated.{json,md}.
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from analysis.rebuttal.reanalysis import load_method  # noqa: E402

SCRATCH = Path(os.environ.get("SCRATCH", "/scratch/lhotsko"))
BASELINES = SCRATCH / "BASELINES"

# label -> (dir, stem, split suffix)
METHODS = {
    "Pretrained": (BASELINES, "pretrained", ""),
    "RAG": (SCRATCH / "RAG_V1_FIM_BAN", "rag_top3_repofim", "_fim_ban"),
    "DRC": (SCRATCH / "DRC_V1_FIM_BAN", "drc", "_fim_ban"),
    "FFT": (BASELINES, "fft_no_oracle", ""),
    "sLoRA": (BASELINES, "single_lora_r16_tuned", ""),
    "Code2LoRA-Static": (BASELINES, "hypernet_no_oracle", ""),
}
REFERENCE = "Code2LoRA-Static"
EDGES = [0, 3, 6, 10, 20, 10 ** 6]


def align(ref_rows, rows):
    idx = defaultdict(deque)
    for j, r in enumerate(rows):
        idx[(r["repo"], r["expected"])].append(j)
    out = []
    for r in ref_rows:
        q = idx[(r["repo"], r["expected"])]
        if not q:
            raise ValueError(f"unmatched instance {r['repo']!r} {r['expected']!r}")
        out.append(rows[q.popleft()]["em"])
    return np.array(out)


def analyze(split):
    data = {lbl: load_method(d, stem, f"{split}{suf}") for lbl, (d, stem, suf) in METHODS.items()}
    missing = [k for k, v in data.items() if v is None]
    if missing:
        raise FileNotFoundError(f"{split}: missing {missing}")
    ref = data[REFERENCE]
    em = {lbl: align(ref, rows) for lbl, rows in data.items()}
    chars = np.array([len(r["expected"]) for r in ref])
    bins = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        m = (chars >= lo) & (chars < hi)
        bins.append({"lo": lo, "hi": hi, "n": int(m.sum()),
                     **{lbl: float(em[lbl][m].mean() * 100) for lbl in em}})
    overall = {lbl: float(v.mean() * 100) for lbl, v in em.items()}
    return {"split": split, "n": len(ref), "overall": overall, "bins": bins}


def to_md(results):
    lines = []
    for res in results:
        labels = list(METHODS)
        lines += [f"## {res['split']} (n={res['n']})", "",
                  "| target chars | n | " + " | ".join(labels) + " |",
                  "|---|---|" + "---|" * len(labels)]
        for b in res["bins"]:
            hi = "inf" if b["hi"] >= 10 ** 6 else b["hi"]
            lines.append(f"| [{b['lo']},{hi}) | {b['n']} | " +
                         " | ".join(f"{b[l]:.1f}" for l in labels) + " |")
        lines.append("| all | {} | ".format(res["n"]) +
                     " | ".join(f"{res['overall'][l]:.1f}" for l in labels) + " |")
        lines.append("")
    return "\n".join(lines)


def main():
    results = [analyze(s) for s in ("cr_test", "ir_test")]
    out = REPO_ROOT / "analysis" / "rebuttal" / "outputs"
    (out / "target_length_calibrated.json").write_text(json.dumps(results, indent=2))
    md = to_md(results)
    (out / "target_length_calibrated.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
