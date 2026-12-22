#!/usr/bin/env python3
"""Instances (OOD, CR or IR test) where Code2LoRA-Evo with another repo's adapter (swap) is worse than
with the repo's own adapter, and the reverse, from the existing adapter-swap run.

The own-adapter OOD eval stores only per-item EM flags (raw_samples), so items are
aligned by position within each shard; the alignment is checked on the per-commit
sequence and per-commit EM before anything is reported.

    python analysis/rebuttal/ood_swap_examples.py [--suite cr_test|ir_test|ood_test]
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

OWN = {"ood_test": "/scratch/lhotsko/TRAINING_CHECKPOINTS/CODE2LORA_GRU_EVAL_V2/h100_v2_gru_3ep_ood",
       "cr_test": "/scratch/lhotsko/TRAINING_CHECKPOINTS/CODE2LORA_GRU_EVAL_V2/h100_v2_gru_3ep_best_sharded",
       "ir_test": "/scratch/lhotsko/TRAINING_CHECKPOINTS/CODE2LORA_GRU_EVAL_V2/h100_v2_gru_3ep_best_sharded"}
SWAP = "/project/6095632/lhotsko/ADAPTER_SWAP_EVO/swap"


def tail(s: str, n: int = 6) -> str:
    return "\n".join(s.rstrip("\n").split("\n")[-n:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="ood_test", choices=sorted(OWN))
    ap.add_argument("--own", default=None)
    ap.add_argument("--swap", default=SWAP)
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-repos", type=int, default=10)
    ap.add_argument("--per-repo", type=int, default=3)
    args = ap.parse_args()
    args.own = args.own or OWN[args.suite]
    args.out = args.out or f"/project/6095632/lhotsko/ADAPTER_SWAP_EVO/{args.suite.split('_')[0]}_swap_examples"

    items = []
    for s in range(4):
        own = json.loads(Path(f"{args.own}/gru_v2_{args.suite}_shard{s}of4.json").read_text())
        swp = json.loads(Path(f"{args.swap}/gru_v2_{args.suite}_shard{s}of4.json").read_text())
        preds = [json.loads(l) for l in open(f"{args.swap}/preds_{args.suite}_shard{s}of4.jsonl")]
        own_em = own["raw_samples"]["exact_match"]
        key = lambda pc: [(r["repo_id"], r["commit_sha"], r["n_qnas"]) for r in pc]
        assert key(own["per_commit"]) == key(swp["per_commit"]), f"shard {s}: commit order differs"
        assert len(own_em) == len(preds) == sum(r["n_qnas"] for r in own["per_commit"]), s
        assert [p["exact_match"] for p in preds] == swp["raw_samples"]["exact_match"], s
        i = 0
        for r in own["per_commit"]:
            chunk = own_em[i:i + r["n_qnas"]]
            assert abs(sum(chunk) / len(chunk) - r["exact_match"]) < 1e-9, (s, r["repo_id"])
            for p in preds[i:i + r["n_qnas"]]:
                assert (p["repo_id"], p["commit_sha"]) == (r["repo_id"], r["commit_sha"])
            i += r["n_qnas"]
        for o, p in zip(own_em, preds):
            items.append({**p, "own_em": float(o), "swap_em": float(p["exact_match"])})

    repos = sorted({it["repo_id"] for it in items})
    donor = {r: repos[(i + len(repos) // 2) % len(repos)] for i, r in enumerate(repos)}

    by_repo = defaultdict(lambda: {"n": 0, "own": 0.0, "swap": 0.0, "hurt": [], "help": 0})
    for it in items:
        b = by_repo[it["repo_id"]]
        b["n"] += 1; b["own"] += it["own_em"]; b["swap"] += it["swap_em"]
        if it["own_em"] == 1 and it["swap_em"] == 0:
            b["hurt"].append(it)
        elif it["own_em"] == 0 and it["swap_em"] == 1:
            b["help"] += 1

    n = len(items)
    hurt = sum(len(b["hurt"]) for b in by_repo.values())
    helped = sum(b["help"] for b in by_repo.values())
    rows = sorted(by_repo.items(), key=lambda kv: (kv[1]["swap"] - kv[1]["own"]) / kv[1]["n"])
    worse = [r for r, b in by_repo.items() if b["swap"] < b["own"]]
    better = [r for r, b in by_repo.items() if b["swap"] > b["own"]]

    out = [f"# {args.suite}: own adapter vs another repo's adapter (Code2LoRA-Evo)\n",
           f"{n:,} items, {len(repos)} repos. Own EM {100*sum(i['own_em'] for i in items)/n:.2f}, "
           f"swap EM {100*sum(i['swap_em'] for i in items)/n:.2f}.\n",
           f"Items correct with own and wrong with swap: **{hurt}**; wrong with own and correct "
           f"with swap: **{helped}**; unchanged: {n - hurt - helped:,}.\n",
           f"Repos where swap is worse: {len(worse)}; better: {len(better)}; "
           f"equal: {len(repos) - len(worse) - len(better)}.\n",
           "Donor = repo halfway around the sorted repo list of the split, at the same relative "
           "history position (`run_code2lora_gru_v2_eval.py --ctx-mode swap`).\n",
           "\n## Repos with the largest drop under swap\n",
           "| Repo | Donor adapter | n | Own EM | Swap EM | Δ (pp) | hurt / helped items |",
           "|---|---|---|---|---|---|---|"]
    for r, b in rows[:args.n_repos]:
        out.append(f"| {r} | {donor[r]} | {b['n']} | {100*b['own']/b['n']:.1f} | "
                   f"{100*b['swap']/b['n']:.1f} | {100*(b['swap']-b['own'])/b['n']:+.1f} | "
                   f"{len(b['hurt'])} / {b['help']} |")
    out.append("\n## Examples (own adapter correct, other repo's adapter wrong)\n")
    for r, b in rows[:args.n_repos]:
        if not b["hurt"]:
            continue
        out.append(f"### {r} (adapter from {donor[r]})\n")
        for it in b["hurt"][:args.per_repo]:
            out += [f"`{it['test_file']}:{it['lineno']}`, commit {it['commit_index']}\n",
                    "```python", tail(it["prefix"]) + "  <-- complete", "```",
                    f"- Target / own adapter: `{it['target']}`",
                    f"- Other repo's adapter: `{it['prediction']}`\n"]

    Path(args.out + ".md").write_text("\n".join(out))
    Path(args.out + ".json").write_text(json.dumps(
        {"n": n, "hurt": hurt, "helped": helped, "repos_worse": len(worse),
         "repos_better": len(better),
         "per_repo": {r: {"n": b["n"], "own_em": b["own"] / b["n"], "swap_em": b["swap"] / b["n"],
                          "hurt": len(b["hurt"]), "helped": b["help"], "donor": donor[r]}
                      for r, b in by_repo.items()}}, indent=1))
    print("\n".join(out[:12 + args.n_repos]))
    print(f"\n-> {args.out}.md")


if __name__ == "__main__":
    main()
