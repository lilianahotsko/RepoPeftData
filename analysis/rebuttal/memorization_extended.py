#!/usr/bin/env python3
"""Two memorization probes beyond verbatim answer leakage (no GPU).

1. Template probe (static track, CR / IR test). Each instance's assertion
   statement is the last line of its prefix plus the target. We abstract it to
   a template (non-keyword identifiers -> ID, numbers -> NUM, strings -> STR)
   and count how often that template occurs among the static training
   statements. EM is reported per template-frequency bin and for statements
   whose exact (whitespace-normalized) text occurs in training. If a method's
   gains came from recalling training templates, they would concentrate in the
   frequent-template bins and vanish on unseen templates.

2. Repository similarity (domain shift). For each CR-test and OOD repository,
   the cosine similarity of its repository embedding (the 2,048-dim input of
   Code2LoRA) to its nearest training repository. Repositories are split into
   similarity terciles; we report instance-weighted EM per tercile and the
   per-repository correlation between similarity and each method's gain. If
   gains came from resemblance to training repositories, they would shrink on
   the least similar ones.

Writes outputs/memorization_extended.{json,md}.
"""
from __future__ import annotations

import io
import json
import keyword
import os
import re
import sys
import tokenize
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from analysis.rebuttal.reanalysis import load_method  # noqa: E402
from analysis.rebuttal.significance_followups import EVO_OTHERS, EVO_REF, load_v2  # noqa: E402

SCRATCH = Path(os.environ.get("SCRATCH", "/scratch/lhotsko"))
PROJ = Path("/project/6095632/lhotsko")
BASELINES = SCRATCH / "BASELINES"
SPLITS = SCRATCH / "REPO_DATASET"
TRAIN_PARQUET = SPLITS / "code2lora_snapshots_hf" / "qna" / "train.parquet"
REPO_STATE_TRAIN = SPLITS / "commit_parquet_hf_v2_shards" / "repo_state" / "train"
REPO_STATE_OOD = SPLITS / "commit_parquet_hf_v2_ood" / "repo_state" / "ood_test"

STATIC_METHODS = {
    "Pretrained": (BASELINES, "pretrained", ""),
    "RAG": (SCRATCH / "RAG_V1_FIM_BAN", "rag_top3_repofim", "_fim_ban"),
    "DRC": (SCRATCH / "DRC_V1_FIM_BAN", "drc", "_fim_ban"),
    "FFT": (BASELINES, "fft_no_oracle", ""),
    "FFT+RAG": (PROJ / "FFT_RAG_FIM_BAN_MARKER" / "fft_orig", "fft_rag256_k5", "_fim_ban"),
    "sLoRA": (BASELINES, "single_lora_r16_tuned", ""),
    "Code2LoRA-Static": (BASELINES, "hypernet_no_oracle", ""),
}
STATIC_REF = "Code2LoRA-Static"
OOD_METHODS = {
    "sLoRA": EVO_OTHERS["sLoRA anchor (reported)"]["ood_test"],
    "Code2LoRA-Static": EVO_OTHERS["Code2LoRA-Static"]["ood_test"],
    "Code2LoRA-Evo": EVO_REF["ood_test"],
}
FREQ_BINS = [(0, 1, "unseen"), (1, 10, "1-9"), (10, 100, "10-99"), (100, 10 ** 9, ">=100")]

_KEEP = set(keyword.kwlist) | {"True", "False", "None"}
_FALLBACK = re.compile(r"""[rRbBuUfF]{0,2}("([^"\\]|\\.)*"|'([^'\\]|\\.)*')|\d[\w.]*|[A-Za-z_]\w*|\S""")


def statement(prefix: str, target: str) -> str:
    return " ".join((prefix.rsplit("\n", 1)[-1] + target).split())


def template(stmt: str) -> str:
    out = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(stmt).readline):
            if tok.type == tokenize.NAME:
                out.append(tok.string if tok.string in _KEEP else "ID")
            elif tok.type == tokenize.NUMBER:
                out.append("NUM")
            elif tok.type == tokenize.STRING:
                out.append("STR")
            elif tok.type in (tokenize.OP, tokenize.ERRORTOKEN) and tok.string.strip():
                out.append(tok.string)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        out = []
        for m in _FALLBACK.finditer(stmt):
            s = m.group(0)
            if m.group(1):
                out.append("STR")
            elif s[0].isdigit():
                out.append("NUM")
            elif s[0].isalpha() or s[0] == "_":
                out.append(s if s in _KEEP else "ID")
            else:
                out.append(s)
    return " ".join(out)


def align(ref_rows, rows):
    idx = defaultdict(deque)
    for j, r in enumerate(rows):
        idx[(r["repo"], r["expected"])].append(j)
    out = []
    for r in ref_rows:
        q = idx[(r["repo"], r["expected"])]
        if not q:
            raise ValueError(f"unmatched instance {r['repo']!r} {r['expected']!r}")
        out.append(rows[q.popleft()]["em"])
    return np.array(out)


def test_prefixes(split):
    """(repo, expected) -> deque of prefixes, in split-file order."""
    repos = json.loads((SPLITS / f"{split}.json").read_text())["repositories"]
    idx = defaultdict(deque)
    for repo, r in repos.items():
        for q in r["qna_pairs"]:
            idx[(repo, q["target"])].append(q["prefix"])
    return idx


def load_static(split):
    data = {lbl: load_method(d, stem, f"{split}{suf}") for lbl, (d, stem, suf) in STATIC_METHODS.items()}
    missing = [k for k, v in data.items() if v is None]
    if missing:
        raise FileNotFoundError(f"{split}: missing {missing}")
    ref = data[STATIC_REF]
    return ref, {lbl: align(ref, rows) for lbl, rows in data.items()}


def template_probe(train_tpl: Counter, train_stmt: set, split):
    ref, em = load_static(split)
    pre = test_prefixes(split)
    tpls, exact = [], []
    for r in ref:
        q = pre[(r["repo"], r["expected"])]
        p = q.popleft() if q else ""
        s = statement(p, r["expected"])
        tpls.append(train_tpl.get(template(s), 0))
        exact.append(s in train_stmt)
    freq = np.array(tpls)
    exact = np.array(exact)

    def row(mask, name):
        return {"bin": name, "n": int(mask.sum()), "pct": float(mask.mean() * 100),
                **{lbl: float(v[mask].mean() * 100) if mask.any() else None for lbl, v in em.items()}}

    bins = [row((freq >= lo) & (freq < hi), name) for lo, hi, name in FREQ_BINS]
    exact_rows = [row(exact, "exact statement seen"), row(~exact, "exact statement unseen")]
    return {"split": split, "n": len(ref), "template_bins": bins, "exact_bins": exact_rows}


def first_commit_state(shard_dir: Path) -> dict:
    """repo_id -> repository-state embedding at its earliest commit."""
    best = {}
    for f in sorted(shard_dir.glob("*.parquet")):
        t = pq.read_table(str(f), columns=["repo_id", "commit_index", "repo_state_embedding"])
        for r, i, e in zip(t.column("repo_id").to_pylist(), t.column("commit_index").to_pylist(),
                           t.column("repo_state_embedding").to_pylist()):
            if e is not None and (r not in best or i < best[r][0]):
                best[r] = (i, e)
    return {r: e for r, (_, e) in best.items()}


def nearest_sim(emb: dict, train_emb: np.ndarray):
    t = train_emb / np.linalg.norm(train_emb, axis=1, keepdims=True)
    out = {}
    for repo, e in emb.items():
        v = np.asarray(e, dtype=np.float64)
        out[repo] = float((t @ (v / np.linalg.norm(v))).max())
    return out


def tercile_report(sim: dict, per_inst_repo: np.ndarray, em: dict, gains: list):
    repos = sorted(sim, key=sim.get)
    n = len(repos)
    cuts = [repos[: n // 3], repos[n // 3: 2 * n // 3], repos[2 * n // 3:]]
    terciles = []
    for name, group in zip(["low", "mid", "high"], cuts):
        m = np.isin(per_inst_repo, group)
        terciles.append({"tercile": name, "n_repos": len(group), "n": int(m.sum()),
                         "sim_lo": sim[group[0]], "sim_hi": sim[group[-1]],
                         **{lbl: float(v[m].mean() * 100) for lbl, v in em.items()}})
    per_repo = {lbl: {r: float(v[per_inst_repo == r].mean() * 100) for r in repos} for lbl, v in em.items()}
    s = np.array([sim[r] for r in repos])
    corr = {}
    for a, b in gains:
        g = np.array([per_repo[a][r] - per_repo[b][r] for r in repos])
        rank = lambda x: np.argsort(np.argsort(x))
        corr[f"{a} - {b}"] = {"pearson": float(np.corrcoef(s, g)[0, 1]),
                              "spearman": float(np.corrcoef(rank(s), rank(g))[0, 1])}
    return {"n_repos": n, "terciles": terciles, "corr_sim_vs_gain": corr}


def main():
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[mem] building training templates", file=sys.stderr)
    t = pq.read_table(str(TRAIN_PARQUET), columns=["prefix", "target"])
    train_tpl, train_stmt = Counter(), set()
    for p, y in zip(t.column("prefix").to_pylist(), t.column("target").to_pylist()):
        s = statement(p or "", y or "")
        train_stmt.add(s)
        train_tpl[template(s)] += 1
    res = {"n_train_statements": t.num_rows, "n_train_templates": len(train_tpl), "template": {}, "similarity": {}}

    for split in ["cr_test", "ir_test"]:
        print(f"[mem] template probe {split}", file=sys.stderr)
        res["template"][split] = template_probe(train_tpl, train_stmt, split)

    print("[mem] repository similarity", file=sys.stderr)
    train_repos = json.loads((SPLITS / "train.json").read_text())["repositories"]
    train_emb = np.array([r["embedding"] for r in train_repos.values()], dtype=np.float64)
    del train_repos

    cr = json.loads((SPLITS / "cr_test.json").read_text())["repositories"]
    sim_cr = nearest_sim({k: v["embedding"] for k, v in cr.items()}, train_emb)
    ref, em = load_static("cr_test")
    res["similarity"]["cr_test"] = tercile_report(
        sim_cr, np.array([r["repo"] for r in ref]), em,
        [("Code2LoRA-Static", "Pretrained"), ("Code2LoRA-Static", "FFT"), ("Code2LoRA-Static", "FFT+RAG")])

    train_emb = np.array(list(first_commit_state(REPO_STATE_TRAIN).values()), dtype=np.float64)
    ood_emb = first_commit_state(REPO_STATE_OOD)
    ood_em = {lbl: load_v2(p) for lbl, p in OOD_METHODS.items()}
    keys = sorted(set.intersection(*(set(v) for v in ood_em.values())))
    keys = [k for k in keys if k[0] in ood_emb]
    sim_ood = nearest_sim({k: ood_emb[k] for k in {k[0] for k in keys}}, train_emb)
    res["similarity"]["ood_test"] = tercile_report(
        sim_ood, np.array([k[0] for k in keys]),
        {lbl: np.array([v[k] for k in keys]) for lbl, v in ood_em.items()},
        [("Code2LoRA-Evo", "sLoRA"), ("Code2LoRA-Evo", "Code2LoRA-Static")])
    res["similarity"]["ood_test"]["n"] = len(keys)

    (out_dir / "memorization_extended.json").write_text(json.dumps(res, indent=2))
    (out_dir / "memorization_extended.md").write_text(to_md(res))
    print(f"[mem] wrote {out_dir / 'memorization_extended.md'}", file=sys.stderr)


def to_md(res):
    L = [f"# Extended memorization probes\n",
         f"{res['n_train_statements']} training statements, {res['n_train_templates']} distinct templates.\n"]
    for split, r in res["template"].items():
        labels = list(STATIC_METHODS)
        L += [f"## Template probe, {split} (n={r['n']})", "",
              "| bin | n | % | " + " | ".join(labels) + " |", "|---|---|---|" + "---|" * len(labels)]
        for b in r["template_bins"] + r["exact_bins"]:
            L.append(f"| {b['bin']} | {b['n']} | {b['pct']:.1f} | " +
                     " | ".join("-" if b[l] is None else f"{b[l]:.1f}" for l in labels) + " |")
        L.append("")
    for split, r in res["similarity"].items():
        labels = [k for k in r["terciles"][0] if k not in ("tercile", "n_repos", "n", "sim_lo", "sim_hi")]
        L += [f"## Nearest-training-repo similarity, {split} ({r['n_repos']} repos)", "",
              "| tercile | repos | n | cos range | " + " | ".join(labels) + " |",
              "|---|---|---|---|" + "---|" * len(labels)]
        for t in r["terciles"]:
            L.append(f"| {t['tercile']} | {t['n_repos']} | {t['n']} | {t['sim_lo']:.3f}-{t['sim_hi']:.3f} | " +
                     " | ".join(f"{t[l]:.1f}" for l in labels) + " |")
        L += ["", "| gain | Pearson | Spearman |", "|---|---|---|"]
        for g, c in r["corr_sim_vs_gain"].items():
            L.append(f"| {g} | {c['pearson']:+.2f} | {c['spearman']:+.2f} |")
        L.append("")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
