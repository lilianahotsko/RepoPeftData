#!/usr/bin/env python3
"""Summarise the Code2LoRA-Evo conditioning ablations (submit_adapter_swap_evo.sh).

EM per (mode, suite) merged over shards, the paired EM difference against the
reported eval with a repo-clustered bootstrap CI, and, where both runs dumped
predictions, the fraction of predictions identical to the own-context run.

    python analysis/rebuttal/adapter_swap_evo_summary.py
"""

import argparse
import glob
import json
import random
from collections import defaultdict
from pathlib import Path

REPORTED = {
    "cr_test": "/scratch/lhotsko/TRAINING_CHECKPOINTS/CODE2LORA_GRU_EVAL_V2/h100_v2_gru_3ep_best_sharded",
    "ir_test": "/scratch/lhotsko/TRAINING_CHECKPOINTS/CODE2LORA_GRU_EVAL_V2/h100_v2_gru_3ep_best_sharded",
    "ood_test": "/scratch/lhotsko/TRAINING_CHECKPOINTS/CODE2LORA_GRU_EVAL_V2/h100_v2_gru_3ep_ood",
}
MODES = ["own", "swap", "mean", "frozen"]
SUITES = ["cr_test", "ir_test", "ood_test"]


def load_per_commit(d, suite):
    """{(repo, sha): (n_qnas, em)} merged over shards; None if any shard is missing/unfinished."""
    files = sorted(glob.glob(f"{d}/gru_v2_{suite}_shard*of4.json"))
    if len(files) != 4:
        return None
    out = {}
    for f in files:
        j = json.loads(Path(f).read_text())
        if not j.get("finalized"):
            return None
        for r in j["per_commit"]:
            out[(r["repo_id"], r["commit_sha"])] = (r["n_qnas"], r["exact_match"])
    return out


def em(pc):
    n = sum(v[0] for v in pc.values())
    return 100 * sum(v[0] * v[1] for v in pc.values()) / n, n


def paired_repo_bootstrap(a, b, n_boot=5000, seed=0):
    """Repo-clustered bootstrap CI of EM(b) - EM(a) over the commits both runs scored."""
    by_repo = defaultdict(lambda: [0.0, 0.0, 0])
    for k in a.keys() & b.keys():
        n = a[k][0]
        r = by_repo[k[0]]
        r[0] += n * a[k][1]; r[1] += n * b[k][1]; r[2] += n
    repos = list(by_repo.values())
    def diff(sample):
        n = sum(r[2] for r in sample)
        return 100 * (sum(r[1] for r in sample) - sum(r[0] for r in sample)) / n
    rng = random.Random(seed)
    boots = sorted(diff([rng.choice(repos) for _ in repos]) for _ in range(n_boot))
    return diff(repos), boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def identical_rate(p1, p2):
    def load(p):
        out = {}
        for line in open(p):
            r = json.loads(line)
            out[(r["repo_id"], r["commit_sha"], r["qna_pos"])] = r["prediction"]
        return out
    a, b = load(p1), load(p2)
    keys = a.keys() & b.keys()
    return sum(a[k] == b[k] for k in keys) / max(len(keys), 1), len(keys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/project/6095632/lhotsko/ADAPTER_SWAP_EVO")
    args = ap.parse_args()
    root = Path(args.root)

    rows = []
    for suite in SUITES:
        ref = load_per_commit(REPORTED[suite], suite)
        ref_em, ref_n = em(ref)
        rows.append(f"| {suite} | reported | {ref_em:.2f} | {ref_n} | - |")
        for mode in MODES:
            pc = load_per_commit(root / mode, suite)
            if pc is None:
                continue
            m_em, m_n = em(pc)
            d, lo, hi = paired_repo_bootstrap(ref, pc)
            rows.append(f"| {suite} | {mode} | {m_em:.2f} | {m_n} | {d:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
    print("| suite | context | EM | n | vs reported (pp, 95% repo-bootstrap CI) |")
    print("|---|---|---|---|---|")
    print("\n".join(rows))

    for suite in SUITES:
        own = sorted(glob.glob(str(root / "own" / f"preds_{suite}_shard*of4.jsonl")))
        swap = sorted(glob.glob(str(root / "swap" / f"preds_{suite}_shard*of4.jsonl")))
        if len(own) == 4 and len(swap) == 4:
            same = n = 0
            for o, s in zip(own, swap):
                r, k = identical_rate(o, s)
                same += r * k; n += k
            print(f"\n{suite}: own vs swap identical predictions {same / n:.1%} of {n}")

    geo = root / "geometry" / "geometry_cr_test.json"
    if geo.exists():
        g = json.loads(geo.read_text())
        print("\ngeometry (cr_test):", json.dumps(
            {k: v for k, v in g.items() if not isinstance(v, dict)}, indent=2))
        print("across-repo adapters (last commit):", json.dumps(
            {k: v for k, v in g["across_repos_last_commit"].get("all_modules", {}).items()
             if not isinstance(v, list)}, indent=2))


if __name__ == "__main__":
    main()
