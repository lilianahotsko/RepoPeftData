#!/usr/bin/env python3
"""Stage A probe generator: conceptual/understanding QA (diff-grounded).

For each commit in the Stage A restrict set, ask gpt-5.4-mini to write a few
question/answer pairs about the *high-level meaning* of the change -- its
purpose, the capability/behaviour it adds, the design rationale, and how a
developer would conceptually use it. Verbatim-detail questions (exact names,
signatures, file paths, literal values) are explicitly forbidden, because the
hypothesis under test is that the Code2LoRA adapter encodes the *gist* of a
repo's history even though it cannot recite exact tokens.

Output mirrors ``create_dataset/generate_qna_batch.py`` 1:1 (same QNA_SCHEMA,
``task="qa"``, ``prefix``=question, ``target``=answer) so the probe parquet
plugs straight into ``run_code2lora_gru_v2_eval.py`` via ``--qnas-dir``.

Synchronous (only ~100 commits) -> no 24h batch wait.

Usage:
  python create_dataset/generate_qa_concept.py \
      --keys-by-suite Code2LoRADemo/human_eval/stageA/keys_by_suite.json \
      --commits-dir /scratch/lhotsko/REPO_DATASET/commit_parquet_hf_v2/commits \
      --out-dir /scratch/lhotsko/REPO_DATASET/qna_qa_stageA_concept/qna \
      --review-out Code2LoRADemo/human_eval/stageA/concept_qna_review.md
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from create_dataset.generate_qna_batch import (  # noqa: E402
    QNA_SCHEMA,
    TASK_ID,
    _TRUNC_NOTE,
    _count_tokens,
    _get_encoder,
    _truncate_diff,
    _write_review_markdown,
    _write_split_parquet,
    get_client,
)

DEFAULT_MODEL = "gpt-5.4-mini"

# Conceptual categories (high-level understanding, NOT verbatim recall).
CONCEPT_CATEGORIES = [
    "purpose",         # overall purpose/intent of the change
    "capability",      # new capability/behaviour it enables, conceptually
    "behavior_shift",  # how the software behaves differently now, conceptually
    "design_rationale",# why the change was approached/structured this way
    "usage_concept",   # conceptually when/why a developer would use it
]
_CONCEPT_HINTS = {
    "purpose": "the overall purpose or intent of this change, in plain language",
    "capability": "what capability or behaviour this change adds or enables, "
                  "described conceptually (not by exact identifiers)",
    "behavior_shift": "how the software's behaviour differs after this change, "
                      "at a conceptual level",
    "design_rationale": "why the change was approached or structured the way it "
                        "was (the engineering reasoning)",
    "usage_concept": "conceptually, when or why a developer would rely on this "
                     "change (not the exact call syntax)",
}

CONCEPT_SYSTEM = (
    "You are a senior software engineer building a dataset that tests whether a "
    "model UNDERSTANDS a software repository at a conceptual level. You are given "
    "the production-code diff of one commit. Write concise question/answer pairs "
    "about the HIGH-LEVEL meaning of the change.\n\n"
    "STRICT RULES:\n"
    "- Questions must be answerable from a conceptual understanding of the "
    "repository and this change -- NOT by reciting exact tokens.\n"
    "- Do NOT ask for exact function/class/variable names, exact signatures or "
    "type annotations, exact file paths, exact import names, or literal values.\n"
    "- Answers must explain the idea/purpose in plain language; name a component "
    "only when essential, and never require verbatim recall.\n"
    "- Avoid yes/no questions. Each answer is 1-3 self-contained sentences.\n"
    "- Base everything on the diff; never invent unsupported details.\n"
    "Respond with JSON only."
)

# Extra rule appended in --neutral mode: forbids the question from leaking the
# answer (naming the chosen approach/decision/mechanism). This de-leaks axes
# like design_rationale, where "Why X rather than Y?" phrasing hands the model
# the answer. All specifics must live in the ANSWER, never the QUESTION.
NEUTRAL_RULE = (
    "\n\nANTI-LEAK RULE (critical): The QUESTION must be NEUTRAL and must NOT "
    "state, name, paraphrase, or hint at the specific decision, approach, "
    "mechanism, component, or option the change actually chose. A reader who "
    "has NOT seen the diff must be unable to guess the answer from the question "
    "alone. Never use 'why X rather than Y' framings that reveal X or Y. Put "
    "ALL specifics only in the ANSWER."
)


def _concept_user_prompt(repo_id: str, commit_sha: str, diff: str,
                         categories: List[str]) -> str:
    cat_lines = [
        f"  {i + 1}. category \"{c}\": ask about {_CONCEPT_HINTS[c]}"
        for i, c in enumerate(categories)
    ]
    cats = "\n".join(cat_lines)
    n = len(categories)
    return (
        f"Repository: {repo_id}\n"
        f"Commit: {commit_sha}\n\n"
        f"Generate exactly {n} conceptual question/answer pairs about the change "
        f"below. Produce one pair for each slot, in this order:\n"
        f"{cats}\n\n"
        f"Only ask conceptual questions clearly supported by the diff; never ask "
        f"for exact identifiers, signatures, paths, or literal values.\n\n"
        f"Return a JSON object with this exact shape:\n"
        f'{{"qnas": [{{"category": "<one of the categories above>", '
        f'"question": "<question text>", "answer": "<answer text>"}}, ...]}}\n'
        f"The \"qnas\" array must contain exactly {n} items in the order above.\n\n"
        f"=== PRODUCTION CODE DIFF START ===\n{diff}\n"
        f"=== PRODUCTION CODE DIFF END ==="
    )


def _fit_concept_diff(diff: str, repo_id: str, commit_sha: str,
                      categories: List[str], max_input_tokens: int) -> str:
    """Trim the diff so system + concept-user prompt fit the token budget."""
    if max_input_tokens <= 0:
        return diff
    overhead = (_count_tokens(CONCEPT_SYSTEM)
                + _count_tokens(_concept_user_prompt(repo_id, commit_sha, "",
                                                     categories))
                + 8)
    budget = max_input_tokens - overhead
    if budget <= 0:
        return ""
    enc = _get_encoder()
    if enc is None:
        approx = budget * 4
        return diff if len(diff) <= approx else diff[:approx] + _TRUNC_NOTE
    toks = enc.encode(diff, disallowed_special=())
    if len(toks) <= budget:
        return diff
    keep = max(0, budget - _count_tokens(_TRUNC_NOTE))
    return enc.decode(toks[:keep]) + _TRUNC_NOTE


_NEEDED = ["repo_id", "cross_repo_split", "commit_index", "commit_sha",
           "in_repo_split", "production_code_diff"]


def _load_commit_meta(commits_dir: Path, suite: str,
                      want: set) -> Dict[tuple, Dict[str, Any]]:
    """Return {(repo,sha): row-meta incl. diff} for wanted keys in a suite.

    ir_* have no dedicated commit parquet; their rows live in train.parquet
    tagged in_repo_split=test/val -- fall back to it like the eval does.
    """
    path = commits_dir / f"{suite}.parquet"
    if not path.is_file() and suite.startswith("ir_"):
        path = commits_dir / "train.parquet"
    if not path.is_file():
        print(f"  [warn] no commits parquet for suite {suite} ({path})")
        return {}
    tbl = pq.read_table(path, columns=_NEEDED)
    out: Dict[tuple, Dict[str, Any]] = {}
    for row in tbl.to_pylist():
        k = (row["repo_id"], row["commit_sha"])
        if k in want and k not in out:
            out[k] = row
    return out


def _parse(content: str, cap: int) -> List[Dict[str, str]]:
    try:
        obj = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return []
    raw = obj.get("qnas") if isinstance(obj, dict) else obj
    if not isinstance(raw, list):
        return []
    out = []
    for i, q in enumerate(raw[:cap]):
        if not isinstance(q, dict):
            continue
        question = str(q.get("question", "")).strip()
        answer = str(q.get("answer", "")).strip()
        if not question or not answer:
            continue
        cat = str(q.get("category", "")).strip()
        if cat not in CONCEPT_CATEGORIES:
            cat = CONCEPT_CATEGORIES[i % len(CONCEPT_CATEGORIES)]
        out.append({"category": cat, "question": question, "answer": answer})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys-by-suite", required=True)
    ap.add_argument("--commits-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--review-out", default=None)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--n-per-commit", type=int, default=len(CONCEPT_CATEGORIES))
    ap.add_argument("--max-input-tokens", type=int, default=4000)
    ap.add_argument("--max-completion-tokens", type=int, default=4000)
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--max-diff-chars", type=int, default=24000)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-retries", type=int, default=3)
    ap.add_argument("--neutral", action="store_true",
                    help="append the anti-leak rule so questions do not reveal "
                         "the chosen approach (de-leaked concept_v2)")
    args = ap.parse_args()

    system_prompt = CONCEPT_SYSTEM + (NEUTRAL_RULE if args.neutral else "")
    print(f"[concept] neutral(anti-leak)={args.neutral}")

    keys_by_suite: Dict[str, list] = json.loads(Path(args.keys_by_suite).read_text())
    categories = CONCEPT_CATEGORIES[:max(1, min(args.n_per_commit,
                                                 len(CONCEPT_CATEGORIES)))]

    # Gather work items (one per commit) with their diffs.
    commits_dir = Path(args.commits_dir)
    items: List[Dict[str, Any]] = []
    for suite, keys in keys_by_suite.items():
        want = {(k[0], k[1]) for k in keys}
        meta = _load_commit_meta(commits_dir, suite, want)
        missing = want - set(meta)
        if missing:
            print(f"  [warn] {suite}: {len(missing)} keys have no diff row")
        for k in keys:
            row = meta.get((k[0], k[1]))
            if row is None:
                continue
            diff = _truncate_diff(row["production_code_diff"] or "",
                                  args.max_diff_chars)
            if not diff.strip():
                continue
            items.append({"suite": suite, "row": row, "diff": diff})
    print(f"[concept] {len(items)} commits to generate "
          f"({args.model}, {len(categories)} q/commit, "
          f"{args.concurrency} workers)")

    client = get_client()
    rows_by_split: Dict[str, List[Dict[str, Any]]] = {}
    failures: List[Dict[str, Any]] = []
    counters = {"ok": 0, "fail": 0, "pairs": 0}
    lock = threading.Lock()

    def work(item):
        row = item["row"]
        diff = _fit_concept_diff(item["diff"], row["repo_id"],
                                 row["commit_sha"], categories,
                                 args.max_input_tokens)
        body = {
            "model": args.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": _concept_user_prompt(
                    row["repo_id"], row["commit_sha"], diff, categories)},
            ],
            "response_format": {"type": "json_object"},
            "max_completion_tokens": args.max_completion_tokens,
        }
        if args.reasoning_effort and args.reasoning_effort.lower() != "none":
            body["reasoning_effort"] = args.reasoning_effort
        last = ("error", "no attempt")
        for attempt in range(args.max_retries + 1):
            try:
                resp = client.chat.completions.create(**body)
                content = resp.choices[0].message.content
            except Exception as e:  # noqa: BLE001
                last = ("error", str(e)[:300])
                time.sleep(1.5 * (attempt + 1))
                continue
            qnas = _parse(content, len(categories))
            if qnas:
                return ("ok", item, qnas)
            last = ("empty", (content or "")[:300])
            time.sleep(1.0 * (attempt + 1))
        return (last[0], item, last[1])

    with cf.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futures = [ex.submit(work, it) for it in items]
        for i, fut in enumerate(cf.as_completed(futures), 1):
            status, item, payload = fut.result()
            row = item["row"]
            with lock:
                if status == "ok":
                    bucket = rows_by_split.setdefault(item["suite"], [])
                    for qi, q in enumerate(payload):
                        bucket.append({
                            "repo_id": row["repo_id"],
                            "cross_repo_split": row["cross_repo_split"],
                            "commit_index": int(row["commit_index"]),
                            "commit_sha": row["commit_sha"],
                            "in_repo_split": row["in_repo_split"],
                            "task": TASK_ID,
                            "question_index": qi,
                            "category": q["category"],
                            "prefix": q["question"],
                            "target": q["answer"],
                        })
                        counters["pairs"] += 1
                    counters["ok"] += 1
                else:
                    counters["fail"] += 1
                    failures.append({"repo_id": row["repo_id"],
                                     "commit_sha": row["commit_sha"],
                                     "reason": status, "detail": payload})
            if i % 20 == 0 or i == len(items):
                print(f"[concept] {i}/{len(items)} "
                      f"(ok={counters['ok']}, fail={counters['fail']})")

    out_dir = Path(args.out_dir)
    for split, rows in rows_by_split.items():
        rows.sort(key=lambda r: (r["repo_id"], r["commit_index"],
                                 r["question_index"]))
        _write_split_parquet(out_dir, split, rows)
    if args.review_out:
        _write_review_markdown(Path(args.review_out), rows_by_split)
    if failures:
        fp = out_dir / "failures.jsonl"
        out_dir.mkdir(parents=True, exist_ok=True)
        with fp.open("w") as fh:
            for r in failures:
                fh.write(json.dumps(r) + "\n")
        print(f"[concept] failures: {fp}")
    print(f"[concept] commits ok={counters['ok']}, failed={counters['fail']}, "
          f"qna pairs={counters['pairs']}")


if __name__ == "__main__":
    main()
