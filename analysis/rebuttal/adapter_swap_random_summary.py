#!/usr/bin/env python3
"""Summarise the Code2LoRA-Static random-donor swap runs (adapter_swap_static.sh, array 10-20).

Per split: EM of the own adapter and of each random-donor seed, items hurt / helped
relative to own, and own EM minus the mean over donor seeds with a repo-clustered
bootstrap CI.

    python analysis/rebuttal/adapter_swap_random_summary.py
"""

import argparse
import glob
import json
import random
from collections import defaultdict
from pathlib import Path


def load(path):
    d = json.loads(Path(path).read_text())
    if d["n"] != d["n_total"]:
        raise SystemExit(f"{path}: unfinished ({d['n']}/{d['n_total']})")
    return d["entries"]


def ok(e):
    return str(e["exact_match"]) == "True"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/project/6095632/lhotsko/ADAPTER_SWAP_STATIC")
    ap.add_argument("--n-boot", type=int, default=5000)
    args = ap.parse_args()

    lines = ["| Split | Adapter | EM | hurt / helped vs own | identical preds |",
             "|---|---|---|---|---|"]
    summary = {}
    for split in ("cr_test", "ir_test"):
        own_path = Path(args.dir) / f"own_{split}.json"
        seeds = sorted(glob.glob(f"{args.dir}/random_s*_{split}.json"))
        if not own_path.exists() or not seeds:
            print(f"{split}: missing own or random runs, skipped")
            continue
        own = load(own_path)
        runs = {Path(p).name.split("_")[1]: load(p) for p in seeds}
        n = len(own)
        lines.append(f"| {split} | own | {100*sum(map(ok, own))/n:.2f} | - | - |")
        per_repo = defaultdict(lambda: [0, 0.0, 0])
        for e in own:
            per_repo[e["repo"]][0] += ok(e)
            per_repo[e["repo"]][2] += 1
        for tag, ents in runs.items():
            assert len(ents) == n and all(a["repo"] == b["repo"] and a["expected"] == b["expected"]
                                          for a, b in zip(own, ents)), tag
            hurt = sum(ok(a) and not ok(b) for a, b in zip(own, ents))
            helped = sum(ok(b) and not ok(a) for a, b in zip(own, ents))
            same = sum(a["got"] == b["got"] for a, b in zip(own, ents))
            lines.append(f"| {split} | random donor {tag} | {100*sum(map(ok, ents))/n:.2f} | "
                         f"{hurt} / {helped} | {100*same/n:.1f}% |")
            for e in ents:
                per_repo[e["repo"]][1] += ok(e) / len(runs)

        repos = list(per_repo.values())
        def diff(sample):
            return 100 * (sum(r[0] for r in sample) - sum(r[1] for r in sample)) / sum(r[2] for r in sample)
        rng = random.Random(0)
        boots = sorted(diff([rng.choice(repos) for _ in repos]) for _ in range(args.n_boot))
        d, lo, hi = diff(repos), boots[int(0.025 * args.n_boot)], boots[int(0.975 * args.n_boot)]
        better = sum(r[0] > r[1] + 1e-9 for r in repos)
        worse = sum(r[0] < r[1] - 1e-9 for r in repos)
        lines.append(f"| {split} | own − mean of {len(runs)} donors | {d:+.2f} pp "
                     f"[{lo:+.2f}, {hi:+.2f}] | own better in {better} / worse in {worse} "
                     f"of {len(repos)} repos | |")
        summary[split] = {"own_minus_donors_pp": d, "ci95": [lo, hi], "n_repos": len(repos),
                          "repos_own_better": better, "repos_own_worse": worse}

    out = "\n".join(lines)
    print(out)
    Path(args.dir, "random_donor_summary.md").write_text(out + "\n")
    Path(args.dir, "random_donor_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
