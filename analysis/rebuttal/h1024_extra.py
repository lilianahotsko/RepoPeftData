#!/usr/bin/env python3
"""Static-track Code2LoRA-Static numbers that no existing script writes out in
one place, computed for a given Code2LoRA-Static prediction file pair:

  * Table 1 row (EM / EditSim / CodeBLEU on CR and IR test)
  * DRC-coverage split (tables/table-oracle_coverage.tex)
  * significance table (tables/table-significance.tex): paired bootstrap,
    repo-clustered bootstrap and McNemar vs. every main-table baseline
  * headline margin over FFT+RAG

Usage:
  python analysis/rebuttal/h1024_extra.py \
      --static "/path/hypernet_no_oracle_{split}.json" --out-dir OUT
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("SCRATCH", "/scratch/lhotsko")
from analysis.rebuttal.reanalysis import mcnemar, paired_bootstrap_diff  # noqa: E402
from analysis.rebuttal.recompute_newbaselines import repo_clustered_paired  # noqa: E402

SCR = Path("/scratch/lhotsko")
PROJ = Path("/project/6095632/lhotsko")
BASELINES = {
    "FFT+RAG": PROJ / "FFT_RAG_FIM_BAN_MARKER/fft_orig/fft_rag256_k5_{split}_fim_ban.json",
    "FFT": SCR / "BASELINES/fft_no_oracle_{split}.json",
    "DRC": SCR / "DRC_V1_FIM_BAN/drc_{split}_fim_ban.json",
    "RAG": SCR / "RAG_V1_FIM_BAN/rag_top3_repofim_{split}_fim_ban.json",
    "sLoRA": SCR / "BASELINES/single_lora_r16_tuned_{split}.json",
    "Text2LoRA": SCR / "BASELINES/text2lora_code_{split}.json",
    "Pretrained": SCR / "BASELINES/pretrained_{split}.json",
}
COVERAGE = SCR / "BASELINES/oracle_context_v2_{split}.json"
SPLITS = ("cr_test", "ir_test")


def _em(e) -> int:
    v = e["exact_match"]
    return int(v is True or str(v).strip().lower() in ("true", "1", "1.0"))


def load(path: Path):
    d = json.load(open(path))
    return d, d["entries"] if isinstance(d, dict) else d


def align(ref_entries, oth_entries):
    """Indices pairing the j-th occurrence of each (repo, expected) key."""
    occ = defaultdict(list)
    for i, e in enumerate(oth_entries):
        occ[(e["repo"], e["expected"])].append(i)
    seen = defaultdict(int)
    ref_idx, oth_idx = [], []
    for i, e in enumerate(ref_entries):
        k = (e["repo"], e["expected"])
        j = seen[k]
        if j < len(occ[k]):
            ref_idx.append(i)
            oth_idx.append(occ[k][j])
        seen[k] = j + 1
    return ref_idx, oth_idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--static", required=True, help="path pattern with {split}")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    res = {"main_row": {}, "coverage": {}, "significance": {}}
    md = []
    for split in SPLITS:
        summ, ref = load(Path(args.static.format(split=split)))
        a_all = np.array([_em(e) for e in ref])
        repos_all = np.array([e["repo"] for e in ref])
        res["main_row"][split] = {
            "n": len(ref),
            "em_pct": float(a_all.mean() * 100),
            "edit_similarity": float(np.mean([e["edit_similarity"] for e in ref])),
            "code_bleu": float(np.mean([e["code_bleu"] for e in ref])),
            "summary_em_pct": summ.get("exact_match_pct") if isinstance(summ, dict) else None,
        }

        _, cov = load(Path(str(COVERAGE).format(split=split)))
        ri, ci = align(ref, cov)
        has = np.array([bool(cov[j].get("had_oracle_context")) for j in ci])
        a = a_all[ri]
        res["coverage"][split] = {
            "n_aligned": len(ri),
            "frac_with_drc_pct": float(has.mean() * 100),
            "em_with_drc_pct": float(a[has].mean() * 100),
            "em_without_drc_pct": float(a[~has].mean() * 100),
        }

        for name, pat in BASELINES.items():
            p = Path(str(pat).format(split=split))
            if not p.exists():
                res["significance"].setdefault(split, {})[name] = {"missing": str(p)}
                continue
            _, oth = load(p)
            ri, oi = align(ref, oth)
            a = a_all[ri]
            b = np.array([_em(oth[j]) for j in oi])
            pb = paired_bootstrap_diff(a.astype(float), b.astype(float))
            rc = repo_clustered_paired(a.astype(float), b.astype(float), repos_all[ri])
            mc = mcnemar(a.astype(int), b.astype(int))
            res["significance"].setdefault(split, {})[name] = {
                "n": len(ri), "em_static": float(a.mean() * 100), "em_other": float(b.mean() * 100),
                "paired_bootstrap": pb, "repo_clustered": rc, "mcnemar": mc,
            }

    md.append("## Table 1 row (Code2LoRA-Static)\n")
    md.append("| Split | n | EM | EditSim | CodeBLEU |")
    md.append("|---|---|---|---|---|")
    for s, r in res["main_row"].items():
        md.append(f"| {s} | {r['n']} | {r['em_pct']:.2f} | {r['edit_similarity']:.4f} | {r['code_bleu']:.4f} |")
    md.append("\n## DRC-coverage split (table-oracle_coverage)\n")
    md.append("| Split | aligned | % with DRC | EM w/ DRC | EM w/o DRC |")
    md.append("|---|---|---|---|---|")
    for s, r in res["coverage"].items():
        md.append(f"| {s} | {r['n_aligned']} | {r['frac_with_drc_pct']:.1f} | "
                  f"{r['em_with_drc_pct']:.1f} | {r['em_without_drc_pct']:.1f} |")
    md.append("\n## Significance (table-significance), Code2LoRA-Static vs.\n")
    md.append("| Split | Baseline | n | EM static | EM other | ΔEM | 95% CI | repo-clust. CI | McNemar b/c | p |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    for s, comps in res["significance"].items():
        for name, r in comps.items():
            if "missing" in r:
                md.append(f"| {s} | {name} | missing: {r['missing']} |||||||")
                continue
            pb, rc, mc = r["paired_bootstrap"], r["repo_clustered"], r["mcnemar"]
            md.append(
                f"| {s} | {name} | {r['n']} | {r['em_static']:.2f} | {r['em_other']:.2f} | "
                f"{pb['delta_pp']:+.1f} | [{pb['low_pp']:+.1f}, {pb['high_pp']:+.1f}] | "
                f"[{rc['low_pp']:+.1f}, {rc['high_pp']:+.1f}] | "
                f"{mc.get('b', '')}/{mc.get('c', '')} | {mc['p']:.1e} |")
    fr = res["significance"].get("cr_test", {}).get("FFT+RAG", {})
    if "paired_bootstrap" in fr:
        md.append(f"\nHeadline margin over FFT+RAG (CR): {fr['paired_bootstrap']['delta_pp']:+.2f} pp")

    (args.out_dir / "extra.json").write_text(json.dumps(res, indent=2, default=float))
    (args.out_dir / "extra.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
