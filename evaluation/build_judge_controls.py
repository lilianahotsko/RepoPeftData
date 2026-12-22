#!/usr/bin/env python3
"""Build judge sanity-control items from a judge_in.jsonl (+ _meta.jsonl).

For a random sample of items, emits records in the format
``llm_judge_qa_batch.py --records`` expects, with the model answer replaced:

  reference     -- answer = the reference itself. A sound judge scores ~2;
                   anything lower is judge noise / over-strictness.
  wrong_commit  -- answer = the system's answer to the same question slot of a
                   DIFFERENT commit in the same repo (another repo if the repo
                   has one commit). A sound judge scores ~0; credit here is
                   what plausible repo-level text earns without commit
                   knowledge, i.e. the leniency floor for the real arm.

Usage:
  python evaluation/build_judge_controls.py \\
      --records .../joint_qa_full/judge_in.jsonl \\
      --meta    .../joint_qa_full/judge_in_meta.jsonl \\
      --out     .../joint_qa_full/judge_controls.jsonl --n 500
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def _load_jsonl(path: Path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()
            if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    recs = _load_jsonl(Path(args.records))
    meta = {m["item_id"]: m for m in _load_jsonl(Path(args.meta))}
    for r in recs:
        m = meta.get(r["item_id"], {})
        r["commit_sha"] = m.get("commit_sha", "")
        r["suite"] = m.get("suite", "")

    by_repo = defaultdict(list)
    for r in recs:
        by_repo[r["repo_id"]].append(r)

    rng = random.Random(args.seed)
    sample = rng.sample(recs, min(args.n, len(recs)))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_same_repo = 0
    with out.open("w", encoding="utf-8") as f:
        for r in sample:
            base = {"repo_id": r["repo_id"], "prefix": r["prefix"],
                    "target": r["target"], "commit_sha": r["commit_sha"],
                    "suite": r["suite"], "source_item": r["item_id"]}
            f.write(json.dumps({**base, "item_id": f"ctl_ref_{r['item_id']}",
                                "control": "reference",
                                "prediction": r["target"]}) + "\n")
            pool = [x for x in by_repo[r["repo_id"]]
                    if x["commit_sha"] != r["commit_sha"]]
            if pool:
                n_same_repo += 1
            else:
                pool = [x for x in recs if x["repo_id"] != r["repo_id"]]
            donor = rng.choice(pool)
            f.write(json.dumps({**base, "item_id": f"ctl_wrong_{r['item_id']}",
                                "control": "wrong_commit",
                                "prediction": donor["prediction"]}) + "\n")
    print(f"[controls] {len(sample)} items x 2 controls -> {out}")
    print(f"[controls] wrong_commit donors from same repo: "
          f"{n_same_repo}/{len(sample)}")


if __name__ == "__main__":
    main()
