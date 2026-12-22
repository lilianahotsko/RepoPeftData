#!/usr/bin/env python3
"""CR-test EM vs. normalized commit position, on the re-evaluated checkpoints.

Same binning as RepoPeft_Paper/scripts/plot_commit_pct_trend.py (qna-weighted
mean per 5% bin, bins need >= 15 repos), with the current runs swapped in.
Methods whose shards are missing or not finalized are skipped and listed.
Writes <out>.pdf / .png and <out>.json / .md with the per-bin numbers.

    python analysis/rebuttal/commit_pct_trend_new.py \
        --output /project/6095632/lhotsko/FIGS_NEW/commit_pct_trend
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "RepoPeft_Paper" / "scripts"))
from plot_commit_pct_trend import aggregate_by_pct_bin, normalize_to_pct  # noqa: E402

OLD = "/scratch/lhotsko/TRAINING_CHECKPOINTS"
NEW = "/project/6095632/lhotsko"


def shards(pattern):
    return sorted(glob.glob(pattern))


METHODS = [
    # Sentinel-banned runs behind the evolution table (35.7 / 36.8 / 36.5).
    dict(key="pretrained", label="Pretrained", color="#9aa0a6", ls="-", marker="o",
         files=["/scratch/lhotsko/BASELINES_V2_FIM_BAN/pretrained__full/baseline_pretrained_cr_test.json"]),
    dict(key="rag", label="RAG", color="#d93025", ls="-", marker="v",
         files=[f"{OLD}/BASELINES_V2/rag_rebuttal/baseline_rag_fim_cr_test.json"]),
    dict(key="drc", label="DRC", color="#ea8600", ls="-", marker="s",
         files=[f"{OLD}/BASELINES_V2/drc_rebuttal/baseline_drc_cr_test.json"]),
    dict(key="slora", label="Single LoRA", color="#7b1fa2", ls="--", marker="D",
         files=shards(f"{NEW}/BASELINES_V2/slora_anchor_banned/baseline_slora_cr_test_shard*of4.json")),
    dict(key="slora_matched", label="Single LoRA (matched, 3 ep)", color="#ce93d8", ls="--", marker="d",
         files=shards(f"{NEW}/BASELINES_V2/slora_irtrain_3ep/baseline_slora_cr_test_shard*of4.json")),
    dict(key="text2lora", label="Text2LoRA", color="#00838f", ls="-.", marker="P",
         files=shards(f"{NEW}/BASELINES_V2/text2lora_full7_marker/baseline_text2lora_cr_test_shard*of4.json")),
    dict(key="text2lora_eos", label="Text2LoRA (EOS)", color="#4dd0e1", ls="-.", marker="X",
         files=shards(f"{NEW}/BASELINES_V2/text2lora_full7_eos_marker/baseline_text2lora_cr_test_shard*of4.json")),
    dict(key="c2l_static", label="Code2LoRA", color="#1a73e8", ls="--", marker="^",
         files=shards(f"{OLD}/CODE2LORA_STATIC_EVAL_V2/h100_v2_static_3ep_run5_ep2/static_v2_cr_test_shard*of*.json")),
    dict(key="c2l_evo", label="Code2LoRA-Evo", color="#0b8043", ls="-", marker="*",
         files=shards(f"{OLD}/CODE2LORA_GRU_EVAL_V2/h100_v2_gru_3ep_best_sharded/gru_v2_cr_test_shard*of*.json")),
    dict(key="c2l_evo_full3ep", label="Code2LoRA-Evo (full 3 ep)", color="#66bb6a", ls="-", marker="*",
         files=shards(f"{NEW}/EVO_V2/full3ep_eval/gru_v2_cr_test_shard*of4.json")),
    dict(key="c2l_evo_v2", label="Code2LoRA-Evo v2", color="#1b5e20", ls="-", marker="*",
         files=shards(f"{NEW}/EVO_V2/v2_pl_base16_eval/gru_v2_cr_test_shard*of4.json")),
]


def load_rows(files):
    """(repo_id, commit_index, n_qnas, em) rows, or None if any shard is unfinished."""
    rows = []
    for f in files:
        d = json.load(open(f))
        if not d.get("finalized"):
            return None
        for r in d.get("per_commit", []):
            n = r.get("n_qnas") or r.get("n")
            em, ci, rid = r.get("exact_match"), r.get("commit_index"), r.get("repo_id")
            if n and em is not None and ci is not None and rid is not None:
                rows.append((rid, int(ci), int(n), float(em)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=f"{NEW}/FIGS_NEW/commit_pct_trend")
    ap.add_argument("--bin-width", type=float, default=5.0)
    ap.add_argument("--min-repos-per-bin", type=int, default=15)
    ap.add_argument("--no-band", action="store_true",
                    help="Omit the qna-weighted +/- 1 std band around each line.")
    args = ap.parse_args()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    agg, info, skipped = {}, {}, []
    for m in METHODS:
        rows = load_rows(m["files"]) if m["files"] else None
        if not rows:
            skipped.append(m["key"])
            continue
        repos = {r[0] for r in rows}
        n_tot = sum(r[2] for r in rows)
        info[m["key"]] = dict(label=m["label"], repos=len(repos), commits=len(rows), qnas=n_tot,
                              overall_em=100 * sum(r[2] * r[3] for r in rows) / n_tot,
                              files=m["files"])
        agg[m["key"]] = aggregate_by_pct_bin(normalize_to_pct(rows), args.bin_width,
                                             args.min_repos_per_bin, band="std")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "legend.fontsize": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for m in METHODS:
        if m["key"] not in agg:
            continue
        x, em, lo, hi, _ = agg[m["key"]]
        head = m["key"].startswith("c2l_evo")
        ax.plot(x, em, color=m["color"], linestyle=m["ls"], marker=m["marker"],
                markersize=5.2 if head else 4.4, linewidth=2.4 if head else 1.6,
                label=m["label"], zorder=4 if head else 2)
        if not args.no_band:
            ax.fill_between(x, lo, hi, color=m["color"], alpha=0.10, linewidth=0)
    ax.set_xlabel("Commit position within the repository's CR-test history (% of total)")
    ax.set_ylabel("Exact-Match accuracy (%)")
    ax.set_ylim(15, 75)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    n_repos = max((v["repos"] for v in info.values()), default=0)
    ax.set_title(f"CR-test accuracy vs. normalized commit position ({n_repos} held-out repos)", pad=8)
    fig.subplots_adjust(bottom=0.30)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4, frameon=False)
    for ext in (".pdf", ".png"):
        fig.savefig(out.with_suffix(ext), bbox_inches="tight", pad_inches=0.15,
                    **({"dpi": 180} if ext == ".png" else {}))

    centers = sorted({float(c) for v in agg.values() for c in v[0]})
    table = {k: {float(c): float(e) for c, e in zip(v[0], v[1])} for k, v in agg.items()}
    covers = {k: {float(c): int(n) for c, n in zip(v[0], v[4])} for k, v in agg.items()}
    out.with_suffix(".json").write_text(json.dumps(
        dict(methods=info, bin_em=table, bin_repos=covers, skipped=skipped,
             bin_width=args.bin_width, min_repos_per_bin=args.min_repos_per_bin), indent=1))

    keys = list(agg)
    lines = ["| Method | repos | commits | QnAs | overall EM |", "|---|---|---|---|---|"]
    lines += [f"| {info[k]['label']} | {info[k]['repos']} | {info[k]['commits']} | {info[k]['qnas']} "
              f"| {info[k]['overall_em']:.1f} |" for k in keys]
    lines += ["", "| bin centre (%) | " + " | ".join(info[k]["label"] for k in keys) + " |",
              "|---|" + "---|" * len(keys)]
    for c in centers:
        lines.append(f"| {c:.1f} | " + " | ".join(
            f"{table[k][c]:.1f}" if c in table[k] else "-" for k in keys) + " |")
    if skipped:
        lines += ["", "Skipped (missing / unfinished): " + ", ".join(skipped)]
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {out}.{{pdf,png,json,md}}")


if __name__ == "__main__":
    main()
