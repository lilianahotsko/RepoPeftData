#!/usr/bin/env python3
"""Pre-registered checks (G1 / G2 / G4) of the Code2LoRA v2 plan.

Each check reads prediction files (``preds_*.jsonl`` written by
``run_crossfile_eval.py`` / ``run_code2lora_v2_eval.py``), computes paired
repo-clustered bootstrap differences, prints a JSON verdict and, with ``--log``,
appends it to ``EXPERIMENT_LOG.md``.

    python analysis/v2/gates.py g1
    python analysis/v2/gates.py g2 --runs tokens_ce_kl_s0 files_ce_kl_s0 --control constant_ce_kl_s0
    python analysis/v2/gates.py g4 --run evo_v2
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "hypernetwork"))
from code2lora_v2.gen import paired_diff, summarize  # noqa: E402

V2 = Path("/project/6095632/lhotsko/C2L_V2")
LOG = Path(__file__).resolve().parents[2] / "EXPERIMENT_LOG.md"


def preds(d: Path, clean: bool = False) -> List[Dict]:
    rows = []
    for f in sorted(d.glob("preds_*.jsonl")):
        rows += [json.loads(l) for l in open(f)]
    return [r for r in rows if r.get("clean", True)] if clean else rows


def _r(x):
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in x.items()}


def g1(args) -> Dict:
    E = V2 / "g1" / "eval"
    out: Dict = {"check": "G1"}
    for split in ("ir_val40", "cr_val", "ir_val150"):
        b, o = preds(E / split / "base", True), preds(E / split / "oracle", True)
        if b and o:
            out[split] = {"base": _r(summarize(b)), "oracle": _r(summarize(o)),
                          "oracle_minus_base": _r(paired_diff(o, b))}
    b, o = preds(E / "ir_val40" / "base", True), preds(E / "ir_val40" / "oracle", True)
    gap = out.get("ir_val40", {}).get("oracle_minus_base", {}).get("diff")
    adapters = {}
    for d in sorted((E / "ir_val40").iterdir()) if (E / "ir_val40").exists() else []:
        if not d.name.startswith(("slora", "plora")):
            continue
        a = preds(d, True)
        if not a:
            continue
        adapters[d.name] = {"em": _r(summarize(a)), "minus_base": _r(paired_diff(a, b))}
        if gap:
            adapters[d.name]["recovered_frac"] = round(adapters[d.name]["minus_base"]["diff"] / gap, 3)
    out["adapters_ir_val40"] = adapters
    shared = [k for k in adapters if k.startswith("slora")]
    per_repo = [k for k in adapters if k.startswith("plora")]
    if shared and per_repo:
        best_p = max(per_repo, key=lambda k: adapters[k]["em"]["em"])
        best_s = max(shared, key=lambda k: adapters[k]["em"]["em"])
        out["per_repo_minus_shared"] = _r(paired_diff(preds(E / "ir_val40" / best_p, True),
                                                      preds(E / "ir_val40" / best_s, True)))
        out["best_per_repo"], out["best_shared"] = best_p, best_s
        rec = adapters[best_p].get("recovered_frac", 0.0)
        out["pass"] = bool(gap is not None and gap >= 0.10 and rec >= 0.5)
        out["criteria"] = {"oracle_gap>=0.10": gap is not None and gap >= 0.10,
                           "per_repo_recovers>=0.5": rec >= 0.5}
        # Revised G1 (EXPERIMENT_LOG 2026-11-27): headroom is the per-repo-LoRA ceiling;
        # it must be repository-specific, i.e. beat the shared LoRA with CI lo > 0.
        ps = out["per_repo_minus_shared"]
        out["revised_pass"] = bool(rec >= 0.5 and ps.get("lo", 0) > 0)
    return out


def g2(args) -> Dict:
    E = V2 / "g2" / "eval"
    out: Dict = {"check": "G2", "runs": {}}
    ctrl = {}
    if args.control:
        for split in ("cr_val", "ir_val"):
            ctrl[split] = preds(E / args.control / f"{split}_own", split == "ir_val")
    for run in args.runs:
        res = {}
        for split in ("cr_val", "ir_val"):
            clean = split == "ir_val"
            own = preds(E / run / f"{split}_own", clean)
            if not own:
                continue
            r = {"own": _r(summarize(own))}
            for m in ("swap", "none", "constant"):
                p = preds(E / run / f"{split}_{m}", clean)
                if p:
                    r[f"own_minus_{m}"] = _r(paired_diff(own, p))
            if ctrl.get(split):
                r["own_minus_control"] = _r(paired_diff(own, ctrl[split]))
            res[split] = r
        sw = [res[s]["own_minus_swap"] for s in res if "own_minus_swap" in res[s]]
        cc = [res[s]["own_minus_control"] for s in res if "own_minus_control" in res[s]]
        res["pass"] = bool(sw and all(x["diff"] >= 0.03 and x["lo"] > 0 for x in sw)
                           and cc and all(x["diff"] >= 0.03 for x in cc))
        out["runs"][run] = res
    passing = [k for k, v in out["runs"].items() if v.get("pass")]
    out["pass"] = bool(passing)
    if out["runs"]:
        out["winner"] = max(out["runs"], key=lambda k: out["runs"][k].get("cr_val", {})
                            .get("own", {}).get("em", 0) + (1 if k in passing else 0))
    return out


def g4(args) -> Dict:
    E = V2 / "evo" / "eval" / args.run
    out: Dict = {"check": "G4"}
    for split in ("cr_test", "ir_test"):
        inc = preds(E / f"{split}_own", True)
        st = preds(E / f"{split}_stale", True)
        rc = preds(E / f"{split}_recompute", True)
        if not inc:
            continue
        r = {"incremental": _r(summarize(inc))}
        if st:
            r["inc_minus_stale"] = _r(paired_diff(inc, st))
        if rc:
            r["recompute_minus_inc"] = _r(paired_diff(rc, inc))
        out[split] = r
    ok = [out[s] for s in ("cr_test", "ir_test") if s in out]
    out["pass"] = bool(ok and all(r.get("inc_minus_stale", {}).get("diff", 0) >= 0.05 and
                                  r.get("recompute_minus_inc", {}).get("diff", 1) <= 0.01 for r in ok))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("check", choices=["g1", "g2", "g4"])
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--control", default="")
    ap.add_argument("--run", default="")
    ap.add_argument("--log", action="store_true")
    args = ap.parse_args()
    res = {"g1": g1, "g2": g2, "g4": g4}[args.check](args)
    res["time"] = dt.datetime.now().isoformat(timespec="minutes")
    (V2 / "gates").mkdir(parents=True, exist_ok=True)
    (V2 / "gates" / f"{args.check}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    if args.log:
        with open(LOG, "a") as f:
            f.write(f"\n### Gate {res['check']} ({res['time']}): pass={res.get('pass')}\n\n"
                    f"```json\n{json.dumps(res, indent=1)[:6000]}\n```\n")


if __name__ == "__main__":
    main()
