"""Compare saved Evo results to shared LoRA and swaps at repository granularity.

Run from the project root with python3 analysis/rebuttal/evo_transfer_check.py.
Intervals reflect repository sampling for fixed checkpoints, not training variation.
"""
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from adapter_swap_evo_summary import REPORTED

ROOT = Path("/project/6095632/lhotsko")


def load(directory, prefix, suite):
    counts = {}
    for i in range(4):
        path = Path(directory) / f"{prefix}_{suite}_shard{i}of4.json"
        data = json.loads(path.read_text())
        if not data["finalized"]:
            raise ValueError(f"Incomplete shard {path}")
        total = hits = 0
        for row in data["per_commit"]:
            key = row["repo_id"], row["commit_sha"]
            n = row["n_qnas"]
            correct = n * row["exact_match"]
            if key in counts or abs(correct - round(correct)) > 1e-6:
                raise ValueError(f"Duplicate commit or invalid count in {path}: {key}")
            counts[key] = n, round(correct)
            total += n
            hits += round(correct)
        summary = data["summary"]
        if total != summary["n"] or abs(hits / total - summary["exact_match"]) > 1e-6:
            raise ValueError(f"Inconsistent shard {path}")
    return counts


def compare(own, other):
    if own.keys() != other.keys():
        raise ValueError("Different commit sets")
    groups = defaultdict(lambda: [0, 0])
    for key, (n, hits) in own.items():
        if other[key][0] != n:
            raise ValueError(f"Different task counts at {key}")
        row = groups[key[0]]
        row[0] += n
        row[1] += hits - other[key][1]
    repos = [groups[k] for k in sorted(groups)]
    size = len(repos)

    def deltas(rows):
        return (100 * sum(d for _, d in rows) / sum(n for n, _ in rows),
                100 * sum(d / n for n, d in rows) / size)

    rng = random.Random(0)
    samples = [deltas(rng.choices(repos, k=size)) for _ in range(5000)]
    for point, values in zip(deltas(repos), zip(*samples)):
        ordered = sorted(values)
        yield f"{point:+.2f} [{ordered[125]:+.2f}, {ordered[4875]:+.2f}]"
    yield f"{sum(d > 0 for _, d in repos)}/{sum(d == 0 for _, d in repos)}/{sum(d < 0 for _, d in repos)}"


def em(rows):
    return 100 * sum(h for _, h in rows.values()) / sum(n for n, _ in rows.values())


if __name__ == "__main__":
    log = Path("slurm_logs/train_c2l_gru_v2_14168429.out").read_text()
    rows = re.findall(r"^\[ep0 repo(\d+)/400=([^\]]+)\].*? ex=(\d+)", log, re.M)[:160]
    seen = {r for _, r, _ in rows}
    if len(seen) != 160 or [int(i) for i, _, _ in rows] != list(range(1, 161)):
        raise ValueError("Cannot reconstruct training exposure")
    print("Examples logged at the best checkpoint:", sum(int(n) for _, _, n in rows))
    print("split | comparator | Evo EM | other EM | item delta [95% CI] | repo delta [95% CI] | W/T/L")
    for suite, directory in REPORTED.items():
        own = load(directory, "gru_v2", suite)
        controls = [("shared", ROOT / "BASELINES_V2/slora_irtrain_3ep", "baseline_slora"),
                    ("swap", ROOT / "ADAPTER_SWAP_EVO/swap", "gru_v2")]
        if suite != "ood_test":
            controls.append(("frozen", ROOT / "ADAPTER_SWAP_EVO/frozen", "gru_v2"))
        for name, folder, prefix in controls:
            other = load(folder, prefix, suite)
            print(suite, name, f"{em(own):.2f}", f"{em(other):.2f}", *compare(own, other), sep=" | ")
            if suite == "ir_test" and name == "shared":
                for exposed in (True, False):
                    a = {k: v for k, v in own.items() if (k[0] in seen) == exposed}
                    b = {k: other[k] for k in a}
                    print("IR exposed" if exposed else "IR unexposed", name,
                          f"{em(a):.2f}", f"{em(b):.2f}", *compare(a, b), sep=" | ")
