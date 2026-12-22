#!/usr/bin/env python3
"""Stage A helper: map the 100 human-eval QA sample keys to their suite.

Reads Code2LoRADemo/human_eval/qa_human_eval_key.jsonl (repo_id, commit_sha per
item) and finds, for each (repo_id, commit_sha), which QA suite parquet under
``qna_qa_hf_v2/qna`` contains it. Writes:

  stageA/restrict_keys.jsonl     {repo_id, commit_sha} per unique sample commit
  stageA/keys_by_suite.json      {suite: [[repo_id, commit_sha], ...]}

So the Stage A eval can be restricted to exactly the sample commits, per suite.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
KEY_FILE = REPO_ROOT / "Code2LoRADemo" / "human_eval" / "qa_human_eval_key.jsonl"
QNA_DIR = Path("/scratch/lhotsko/REPO_DATASET/qna_qa_hf_v2/qna")
# commit_parquet_hf_v2 has its own cr_*/ood files; ir_* fall back to train.
SUITES = ["cr_test", "cr_val", "ir_test", "ir_val", "ood_test", "train"]
OUT_DIR = REPO_ROOT / "Code2LoRADemo" / "human_eval" / "stageA"


def main() -> None:
    sample = [json.loads(l) for l in KEY_FILE.read_text().splitlines() if l.strip()]
    want = {(r["repo_id"], r["commit_sha"]) for r in sample}
    print(f"sample items: {len(sample)}  unique (repo,commit): {len(want)}")

    # Build membership: (repo, sha) -> set of suites whose qna parquet has it.
    found: dict[tuple[str, str], set[str]] = defaultdict(set)
    for suite in SUITES:
        p = QNA_DIR / f"{suite}.parquet"
        if not p.is_file():
            print(f"  [skip] no {p}")
            continue
        tbl = pq.read_table(p, columns=["repo_id", "commit_sha"])
        repos = tbl.column("repo_id").to_pylist()
        shas = tbl.column("commit_sha").to_pylist()
        present = set(zip(repos, shas))
        hit = want & present
        for k in hit:
            found[k].add(suite)
        print(f"  {suite:9s}: {len(hit):3d} sample commits present")

    # Assign each wanted key to one suite (prefer eval suites over train).
    priority = ["cr_test", "ir_test", "cr_val", "ir_val", "ood_test", "train"]
    keys_by_suite: dict[str, list] = defaultdict(list)
    unresolved = []
    for k in want:
        suites = found.get(k)
        if not suites:
            unresolved.append(k)
            continue
        chosen = next((s for s in priority if s in suites), sorted(suites)[0])
        keys_by_suite[chosen].append([k[0], k[1]])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "restrict_keys.jsonl").open("w") as f:
        for k in sorted(want):
            if k not in unresolved:
                f.write(json.dumps({"repo_id": k[0], "commit_sha": k[1]}) + "\n")
    (OUT_DIR / "keys_by_suite.json").write_text(
        json.dumps({s: v for s, v in keys_by_suite.items()}, indent=2)
    )

    print("\n=== suite assignment ===")
    for s in priority:
        if keys_by_suite.get(s):
            print(f"  {s:9s}: {len(keys_by_suite[s])}")
    if unresolved:
        print(f"\n[warn] {len(unresolved)} sample commits not found in any qna "
              f"suite parquet:")
        for k in unresolved[:10]:
            print("   ", k)
    print(f"\nwrote {OUT_DIR/'restrict_keys.jsonl'} and "
          f"{OUT_DIR/'keys_by_suite.json'}")


if __name__ == "__main__":
    main()
