"""Mine illustrative Code2LoRA *failures* on assert_rhs for an honest
limitations example: cases where the adapter predicts a plausible
repository-specific symbol but the wrong one (as opposed to trivial noise).
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections import OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluation.data_utils import load_split

BASE = Path(os.environ.get("SCRATCH", "")) / "BASELINES"
SPLITS = Path(os.environ.get("SCRATCH", "")) / "REPO_DATASET"


def group(seq, key):
    out = OrderedDict()
    for x in seq:
        out.setdefault(key(x), []).append(x)
    return out


def main():
    items = load_split(SPLITS, "cr_test")
    e_c2l = json.loads((BASE / "hypernet_no_oracle_cr_test.json").read_text())["entries"]
    g_items, g_c2l = group(items, lambda x: x["repo"]), group(e_c2l, lambda x: x["repo"])

    sym = re.compile(r"^[A-Za-z_]\w*(\.\w+|\[[^\]]*\]|\([^)]*\))*\)?$")
    out = []
    for repo, its in g_items.items():
        a = g_c2l.get(repo)
        if not a or len(a) != len(its):
            continue
        for it, ea in zip(its, a):
            if ea["exact_match"]:
                continue
            tgt, got = (it["target"] or "").strip(), (ea["got"] or "").strip()
            if not tgt or not got or len(tgt) > 40 or len(got) > 40:
                continue
            # plausible-but-wrong: both sides are symbolic, and the prediction
            # is not merely a truncation / punctuation variant of the target.
            if not (sym.match(tgt) and sym.match(got)):
                continue
            if tgt.rstrip(")") == got.rstrip(")"):
                continue
            lines = [l for l in (it["prefix"] or "").rstrip().splitlines() if l.strip()]
            shares_root = got.split(".")[0].split("[")[0] == tgt.split(".")[0].split("[")[0]
            out.append({
                "repo": repo, "shares_root": shares_root,
                "ctx": lines[-1].strip()[-90:] if lines else "",
                "target": tgt, "got": got,
            })

    near = [x for x in out if x["shares_root"]]
    print(f"C2L failures with symbolic ref AND symbolic prediction: {len(out)}")
    print(f"  of which same root object (plausible near-miss): {len(near)}")
    for x in near[:15]:
        print(f"\n{x['repo']}\n  ctx : ...{x['ctx']}\n  ref : {x['target']}\n  C2L : {x['got']}  (wrong)")


if __name__ == "__main__":
    main()
