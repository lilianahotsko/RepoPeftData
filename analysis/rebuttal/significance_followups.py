#!/usr/bin/env python3
"""Paired significance for the follow-up runs (FFT+RAG with target marker,
Text2LoRA in its training format, matched evolution sLoRA, ban control).

Static track: per-QnA pairing against Code2LoRA-Static
(hypernet_no_oracle_{split}.json), aligned by (repo, expected).
Evolution / OOD: per-QnA pairing against Code2LoRA-Evo, aligned by
(repo, commit, position-within-commit) from the sharded v2 JSONs.

For every pair: EM of both, paired bootstrap of the EM difference (5,000
resamples), repo-clustered paired bootstrap, McNemar with continuity
correction. Missing inputs are reported and skipped, so the script can be
re-run as more jobs finish.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from analysis.rebuttal.reanalysis import mcnemar, paired_bootstrap_diff  # noqa: E402
from analysis.rebuttal.recompute_newbaselines import repo_clustered_paired  # noqa: E402

SCRATCH = Path(os.environ.get("SCRATCH", "/scratch/lhotsko"))
PROJ = Path("/project/6095632/lhotsko")
CK = SCRATCH / "TRAINING_CHECKPOINTS"

STATIC_REF = ("Code2LoRA-Static", SCRATCH / "BASELINES" / "hypernet_no_oracle_{split}.json")
FFT_RAG = PROJ / "FFT_RAG_FIM_BAN_MARKER"
STATIC_OTHERS = {
    **{f"FFT(orig)+RAG {c}": FFT_RAG / "fft_orig" / f"fft_{c}_{{split}}_fim_ban.json"
       for c in ("rag256_k5", "rag256_k5_repofim", "rag_k3", "rag_k3_repofim")},
    **{f"FFT(EOS)+RAG {c}": FFT_RAG / "fft_eos" / f"fft_{c}_{{split}}_fim_ban.json"
       for c in ("rag256_k5", "rag256_k5_repofim", "rag_k3", "rag_k3_repofim")},
    "FFT(EOS)": PROJ / "STATIC_EOS/results/fft_eos_{split}.json",
    "sLoRA(EOS)": PROJ / "STATIC_EOS/results/single_lora_r16_tuned_eos_{split}.json",
    "FFT(EOS)+RAG naive 256/k5": PROJ / "STATIC_EOS/results/fft_eos_rag256_k5_{split}.json",
    "sLoRA(EOS)+RAG naive 256/k5":
        PROJ / "STATIC_EOS/results/single_lora_r16_tuned_eos_rag256_k5_{split}.json",
    "Text2LoRA (reported)": SCRATCH / "BASELINES" / "text2lora_code_{split}.json",
    "Text2LoRA SFT (marker)": PROJ / "T2L_FAIR/static_eval/full7_marker/{split}.json",
    "Text2LoRA SFT EOS (marker)": PROJ / "T2L_FAIR/static_eval/full7_eos_marker/{split}.json",
}

EVO_REF = {
    "cr_test": CK / "CODE2LORA_GRU_EVAL_V2/h100_v2_gru_3ep_best_sharded/gru_v2_cr_test_shard*of4.json",
    "ir_test": CK / "CODE2LORA_GRU_EVAL_V2/h100_v2_gru_3ep_best_sharded/gru_v2_ir_test_shard*of4.json",
    "ood_test": CK / "CODE2LORA_GRU_EVAL_V2/h100_v2_gru_3ep_ood/gru_v2_ood_test_shard*of4.json",
}
EVO_OTHERS = {
    "sLoRA matched (IR-train, 3 ep)":
        PROJ / "BASELINES_V2/slora_irtrain_3ep/baseline_slora_{suite}_shard*of4.json",
    "sLoRA anchor (banned re-eval)":
        PROJ / "BASELINES_V2/slora_anchor_banned/baseline_slora_{suite}_shard*of4.json",
    "sLoRA anchor (reported)": {
        "cr_test": CK / "BASELINES_V2/slora_h100_v2_anchor_sharded/baseline_slora_cr_test_shard*of4.json",
        "ir_test": CK / "BASELINES_V2/slora_h100_v2_anchor_sharded/baseline_slora_ir_test_shard*of4.json",
        "ood_test": CK / "BASELINES_V2/slora_h100_v2_anchor_ood/baseline_slora_ood_test_shard*of4.json",
    },
    "Text2LoRA SFT (marker)":
        PROJ / "BASELINES_V2/text2lora_full7_marker/baseline_text2lora_{suite}_shard*of4.json",
    "Text2LoRA SFT EOS (marker)":
        PROJ / "BASELINES_V2/text2lora_full7_eos_marker/baseline_text2lora_{suite}_shard*of4.json",
    "Code2LoRA-Static": {
        "cr_test": CK / "CODE2LORA_STATIC_EVAL_V2/h100_v2_static_3ep_run5_ep2/static_v2_cr_test_shard*of4.json",
        "ir_test": CK / "CODE2LORA_STATIC_EVAL_V2/h100_v2_static_3ep_run5_ep2/static_v2_ir_test_shard*of4.json",
        "ood_test": CK / "CODE2LORA_STATIC_EVAL_V2/h100_v2_ood_run5/static_v2_ood_test_shard*of4.json",
    },
}


def _glob(pattern: Path):
    return sorted(pattern.parent.glob(pattern.name))


def load_static(path: Path):
    if not path.exists():
        return None
    entries = json.loads(path.read_text())["entries"]
    if not entries:
        return None
    return ([(e["repo"], e["expected"]) for e in entries],
            np.array([1.0 if e["exact_match"] else 0.0 for e in entries]),
            np.array([e["repo"] for e in entries]))


def load_v2(pattern: Path):
    files = _glob(pattern)
    if len(files) != 4:
        return None
    out = {}
    for f in files:
        d = json.loads(f.read_text())
        if not d.get("finalized", True):
            return None
        em = d["raw_samples"]["exact_match"]
        pos = 0
        for c in d["per_commit"]:
            for k in range(c["n_qnas"]):
                out[(c["repo_id"], c["commit_sha"], k)] = float(em[pos])
                pos += 1
        if pos != len(em):
            raise SystemExit(f"raw_samples / per_commit mismatch in {f}")
    return out


def compare(a, b, repos):
    return {
        "n": int(len(a)),
        "em_ref": float(a.mean() * 100), "em_other": float(b.mean() * 100),
        "paired_bootstrap": paired_bootstrap_diff(a, b),
        "repo_clustered": repo_clustered_paired(a, b, repos),
        "mcnemar": mcnemar(a.astype(int), b.astype(int)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=PROJ / "SIGNIFICANCE_FOLLOWUPS")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    res, lines, missing = {"static": {}, "evolution": {}}, [], []

    for split in ("cr_test", "ir_test"):
        ref = load_static(Path(str(STATIC_REF[1]).format(split=split)))
        for name, pat in STATIC_OTHERS.items():
            p = Path(str(pat).format(split=split))
            oth = load_static(p)
            if ref is None or oth is None:
                missing.append(f"static {split} {name}: {p}")
                continue
            if oth[0] == ref[0]:
                keep = list(range(len(ref[0])))
                b = oth[1]
            else:
                # Partial / reordered outputs: pair the j-th occurrence of each
                # (repo, expected) key with the j-th occurrence in the reference.
                occ: dict = {}
                for i, k in enumerate(oth[0]):
                    occ.setdefault(k, []).append(i)
                seen: dict = {}
                keep, other_idx = [], []
                for i, k in enumerate(ref[0]):
                    j = seen.get(k, 0)
                    if j < len(occ.get(k, [])):
                        keep.append(i)
                        other_idx.append(occ[k][j])
                    seen[k] = j + 1
                b = oth[1][other_idx]
            a = ref[1][keep]
            r = compare(a, b, ref[2][keep])
            r["n_ref"], r["n_other"] = len(ref[0]), len(oth[0])
            res["static"].setdefault(split, {})[name] = r

    for suite, ref_pat in EVO_REF.items():
        ref = load_v2(ref_pat)
        for name, pat in EVO_OTHERS.items():
            p = pat[suite] if isinstance(pat, dict) else Path(str(pat).format(suite=suite))
            oth = load_v2(p)
            if ref is None or oth is None:
                missing.append(f"evolution {suite} {name}: {p}")
                continue
            keys = sorted(set(ref) & set(oth))
            a = np.array([ref[k] for k in keys])
            b = np.array([oth[k] for k in keys])
            r = compare(a, b, np.array([k[0] for k in keys]))
            r["n_ref"], r["n_other"] = len(ref), len(oth)
            res["evolution"].setdefault(suite, {})[name] = r

    lines.append("| Track | Split | Reference | Other | n | EM ref | EM other | Δ (pp) | "
                 "95% CI | repo-clustered CI | McNemar p |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for track, ref_name in (("static", STATIC_REF[0]), ("evolution", "Code2LoRA-Evo")):
        for split, comps in res[track].items():
            for name, r in comps.items():
                pb, rc = r["paired_bootstrap"], r["repo_clustered"]
                lines.append(
                    f"| {track} | {split} | {ref_name} | {name} | {r['n']} | "
                    f"{r['em_ref']:.1f} | {r['em_other']:.1f} | {pb['delta_pp']:+.1f} | "
                    f"[{pb['low_pp']:+.1f}, {pb['high_pp']:+.1f}] | "
                    f"[{rc['low_pp']:+.1f}, {rc['high_pp']:+.1f}] | {r['mcnemar']['p']:.1e} |")
    if missing:
        lines += ["", "Missing inputs (not yet produced):", ""] + [f"- {m}" for m in missing]
    (args.out_dir / "significance_followups.json").write_text(json.dumps(res, indent=2))
    (args.out_dir / "significance_followups.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
