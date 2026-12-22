#!/usr/bin/env python3
"""Batch LLM-as-judge evaluation of repository-QA answers.

A cost-saving variant of ``evaluation/llm_judge_qa.py``: instead of synchronous
calls, requests are submitted through the OpenAI **Batch API**
(``/v1/chat/completions``, 24h window), which is ~50% cheaper. The rubric and
prompts are imported verbatim from ``evaluation/llm_judge_qa.py`` so batch
judgments are directly comparable to the synchronous judge and can be fed to
``evaluation/score_human_eval.py`` for two-judge Cohen's kappa agreement.

Judging method (per Zheng et al. 2023, https://arxiv.org/pdf/2306.05685):
  * Single-answer grading with a stable rubric (scalable; 3.1).
  * Reference-guided: the MODEL ANSWER is scored against a diff-aware
    REFERENCE answer (3.4) -- the recommended fix for factual/grounded tasks.
  * Verbosity-bias mitigation: the shared prompt instructs "do not reward
    verbosity" (3.3).
  * Explainability: each judgment carries a one-sentence rationale (3.2).
  * Position bias does NOT apply here: it is specific to *pairwise* comparison
    (3.3). A pairwise + position-swap judge (A/B systems) is a possible future
    extension but is intentionally out of scope for single-answer grading.

Because batches are asynchronous, the workflow has three phases (subcommands),
plus a ``run`` convenience that chains them:

    # 1. build request shard(s), upload, create batch(es), write a manifest
    python evaluation/llm_judge_qa_batch.py submit \
        --sheet    Code2LoRADemo/human_eval/qa_human_eval_sample.csv \
        --work-dir Code2LoRADemo/human_eval/batch_judge_work \
        --model gpt-5.4-mini --sample 10 --seed 13

    # 2. poll until every batch reaches a terminal state
    python evaluation/llm_judge_qa_batch.py poll \
        --work-dir Code2LoRADemo/human_eval/batch_judge_work --wait

    # 3. download outputs, parse, write filled CSV + raw JSONL
    python evaluation/llm_judge_qa_batch.py fetch \
        --work-dir Code2LoRADemo/human_eval/batch_judge_work \
        --out      Code2LoRADemo/human_eval/qa_llm_judge_gpt54mini_batch.csv

    # ...or all three with polling in between
    python evaluation/llm_judge_qa_batch.py run \
        --sheet    Code2LoRADemo/human_eval/qa_human_eval_sample.csv \
        --work-dir Code2LoRADemo/human_eval/batch_judge_work \
        --out      Code2LoRADemo/human_eval/qa_llm_judge_gpt54mini_batch.csv \
        --model gpt-5.4-mini --sample 10 --seed 13

The OpenAI key is read from ``OPENAI_API_KEY`` (loaded from the repo-root
``.env`` if present).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from create_dataset.generate_qna_batch import get_client  # noqa: E402
from evaluation.llm_judge_qa import SYSTEM_PROMPT, build_user_prompt  # noqa: E402

DEFAULT_MODEL = "gpt-5.4-mini"
DEFAULT_SHEET = "Code2LoRADemo/human_eval/qa_human_eval_sample.csv"

# OpenAI SDK calls (esp. multipart file uploads) can otherwise hang
# indefinitely on a transient network stall. Bound every request and let the
# SDK retry with backoff instead of blocking forever.
_REQUEST_TIMEOUT_S = 60.0
_CONNECT_TIMEOUT_S = 10.0
_MAX_RETRIES = 5


def _judge_client():
    """OpenAI client with bounded timeouts + retries (avoids indefinite hangs)."""
    client = get_client()
    try:
        import httpx  # noqa: E402 (dep of openai)
        timeout: Any = httpx.Timeout(_REQUEST_TIMEOUT_S, connect=_CONNECT_TIMEOUT_S)
    except ImportError:  # pragma: no cover
        timeout = _REQUEST_TIMEOUT_S
    return client.with_options(timeout=timeout, max_retries=_MAX_RETRIES)

# OpenAI Batch hard limits (kept conservative for headroom).
MAX_REQUESTS_PER_BATCH = 40_000      # API max is 50k
MAX_BATCH_FILE_BYTES = 180 * 1024 * 1024  # API max is 200 MB

_TERMINAL = {"completed", "failed", "expired", "cancelled"}

# Column headers for the blind sheet / reconstructed CSV. Must match
# evaluation/build_human_eval_sample.py so evaluation/score_human_eval.py reads
# the filled result.
_SHEET_FIELDNAMES = [
    "item_id",
    "repo",
    "question",
    "reference_answer",
    "model_answer",
    "correctness (2=correct, 1=partially, 0=incorrect)",
    "grounding (1=repo-specific, 0=generic/hallucinated)",
    "notes",
]


# --------------------------------------------------------------------------- #
# Rubrics
#
# Each rubric is a dict describing one judging task. The default ``correctness``
# rubric reuses the exact prompt/parse/output of the synchronous judge
# (evaluation/llm_judge_qa.py) so its results stay byte-identical and remain
# ``score_human_eval.py``-compatible. The ``answerability`` and ``quality``
# rubrics are judge-only secondary analyses (see the module docstring):
#
#   answerability -- can the question be answered from repo-level knowledge
#                    WITHOUT the specific commit diff? (question + reference)
#   quality       -- paper-style reference-guided 1-10 grading + grounding
#                    (question + reference + model answer; Zheng et al. Fig 10)
#
# A rubric provides:
#   system_prompt : str
#   user_prompt   : (row) -> str
#   parse         : (content:str) -> dict | None   (None = unparseable/invalid)
#   fieldnames    : list[str]                       (output CSV header)
#   row_writer    : (cid, row, j|None) -> dict      (one output CSV row)
#   summary       : (list[dict]) -> None            (prints a short summary)
# --------------------------------------------------------------------------- #

# --- answerability rubric --------------------------------------------------- #

ANSWERABILITY_SYSTEM = """\
You decide whether a QUESTION about a specific commit in a software repository
can be answered correctly from general knowledge of the repository's code and
history, WITHOUT seeing that specific commit's diff. You are given the QUESTION
and the REFERENCE answer (what a correct answer must contain).

Output 1 (answerable) if a developer broadly familiar with the repository could
produce the reference answer from repository-level knowledge -- stable APIs,
module structure, overall behavior.

Output 0 (not answerable) if producing the reference answer requires reading
that one commit's diff -- e.g. the question uses deictic phrasing like "this
commit" / "this change", or the reference hinges on exact new identifiers,
signatures, file lists, or values that only the specific diff reveals.

Judge the question, not any model answer. Respond with a JSON object:
{"answerable": 0|1, "rationale": "<one sentence>"}."""


def _answerability_user_prompt(row: Dict[str, str]) -> str:
    return (
        f"REPOSITORY: {row.get('repo','')}\n\n"
        f"QUESTION:\n{row.get('question','')}\n\n"
        f"REFERENCE:\n{row.get('reference_answer','')}"
    )


def _parse_answerability(content: str) -> Optional[Dict[str, Any]]:
    try:
        out = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return None
    try:
        a = int(out["answerable"])
    except (KeyError, TypeError, ValueError):
        return None
    if a not in (0, 1):
        return None
    return {"answerable": a, "rationale": str(out.get("rationale", ""))}


def _answerability_row(cid: str, row: Dict[str, str],
                       j: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "item_id": cid,
        "repo": row.get("repo", ""),
        "question": row.get("question", ""),
        "reference_answer": row.get("reference_answer", ""),
        "answerable": ("" if j is None else str(j["answerable"])),
        "rationale": ("" if j is None else j["rationale"]),
    }


def _answerability_summary(js: List[Dict[str, Any]]) -> None:
    n = len(js)
    if not n:
        return
    yes = sum(j["answerable"] for j in js)
    print(f"answerable (no-diff): {yes}/{n} ({yes/n:.0%})  "
          f"requires-diff: {n-yes}/{n} ({(n-yes)/n:.0%})")


# --- quality rubric --------------------------------------------------------- #

QUALITY_SYSTEM = """\
You are an expert software engineer grading an answer produced by a coding
assistant. Each item has a QUESTION about a specific commit in a software
repository, a REFERENCE answer (written by a strong model that saw the actual
commit diff), and a MODEL ANSWER produced by the system under evaluation
(which saw only a learned representation of the repository history).

Begin by comparing the MODEL ANSWER with the REFERENCE and identifying any
mistakes or omissions. Then rate the MODEL ANSWER on a scale of 1 to 10
(reference-guided quality):
  1-2  = almost entirely wrong or irrelevant to the reference.
  3-4  = mostly wrong but touches the right area.
  5-6  = partially correct: right topic, notable factual errors or omissions.
  7-8  = largely correct: minor errors or missing detail.
  9-10 = fully consistent with the reference (wording/detail may differ).
Do not reward verbosity; a longer answer is not automatically better.

Also judge grounding -- is the answer about *this* repository?
  1 = repo-specific: names files, APIs, identifiers, or behaviors plausibly
      belonging to this repository and consistent with the reference.
  0 = generic or hallucinated: could apply to almost any project, or invents
      entities unsupported by the reference.

Respond with a JSON object:
{"quality": 1-10, "grounding": 0|1, "rationale": "<one sentence>"}."""


def _quality_user_prompt(row: Dict[str, str]) -> str:
    return (
        f"REPOSITORY: {row.get('repo','')}\n\n"
        f"QUESTION:\n{row.get('question','')}\n\n"
        f"REFERENCE:\n{row.get('reference_answer','')}\n\n"
        f"MODEL ANSWER:\n{row.get('model_answer','')}"
    )


def _parse_quality(content: str) -> Optional[Dict[str, Any]]:
    try:
        out = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return None
    try:
        q, g = int(out["quality"]), int(out["grounding"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (1 <= q <= 10) or g not in (0, 1):
        return None
    return {"quality": q, "grounding": g,
            "rationale": str(out.get("rationale", ""))}


def _quality_row(cid: str, row: Dict[str, str],
                 j: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "item_id": cid,
        "repo": row.get("repo", ""),
        "question": row.get("question", ""),
        "reference_answer": row.get("reference_answer", ""),
        "model_answer": row.get("model_answer", ""),
        "quality": ("" if j is None else str(j["quality"])),
        "grounding": ("" if j is None else str(j["grounding"])),
        "rationale": ("" if j is None else j["rationale"]),
    }


def _quality_summary(js: List[Dict[str, Any]]) -> None:
    n = len(js)
    if not n:
        return
    qs = [j["quality"] for j in js]
    grnd = [j["grounding"] for j in js]
    buckets = {"1-2": 0, "3-4": 0, "5-6": 0, "7-8": 0, "9-10": 0}
    for q in qs:
        if q <= 2:
            buckets["1-2"] += 1
        elif q <= 4:
            buckets["3-4"] += 1
        elif q <= 6:
            buckets["5-6"] += 1
        elif q <= 8:
            buckets["7-8"] += 1
        else:
            buckets["9-10"] += 1
    print(f"quality (1-10): mean={sum(qs)/n:.2f}  "
          f"dist=" + "  ".join(f"{k}:{v}" for k, v in buckets.items()))
    print(f"grounding:   repo-specific={sum(grnd)}/{n} ({sum(grnd)/n:.0%})")


# --- keypoint rubric -------------------------------------------------------- #
# Decomposed, reference-guided grading. The judge first lists the reference's
# key points, scores coverage per point, and reports contradiction, invented
# specifics, and specificity as separate axes. This splits the old "grounding"
# flag, which mixed "generic" with "hallucinated" (inter-judge kappa 0.30).

KEYPOINT_SYSTEM = """\
You are an expert software engineer grading answers to questions about one
specific commit in a software repository.

Each item has:
- QUESTION: asked about one commit.
- REFERENCE: a gold answer written by a strong model that read the commit diff.
  Treat it as ground truth.
- MODEL ANSWER: produced by the system under evaluation, which did NOT see the
  diff. It may be cut off at the end by a length limit; ignore the truncation.

Grade in this order.

1. key_points: the 1-4 atomic facts in the REFERENCE that answer the QUESTION,
   most important first. Skip background that merely restates the question.

2. coverage: one score per key point, same order:
   2 = the MODEL ANSWER clearly states it (paraphrase is fine);
   1 = states it vaguely or partially, or only names the general area;
   0 = missing or contradicted.

3. contradiction: 1 if the MODEL ANSWER asserts something that conflicts with
   the REFERENCE (wrong behaviour, wrong direction of change, wrong component,
   wrong purpose); otherwise 0.

4. unsupported_specifics: concrete entities in the MODEL ANSWER (files,
   functions, classes, parameters, config keys, values, libraries) that appear
   in neither the REFERENCE nor the QUESTION:
   0 = none; 1 = some, peripheral to the answer; 2 = the answer is built on them.
   They are unverifiable, not proven wrong: do not lower coverage for them
   unless they contradict the REFERENCE.

5. specificity, independent of correctness:
   0 = generic: would fit almost any repository or commit;
   1 = specific to the domain/topic of this change, but names no code entities;
   2 = names concrete code entities or behaviours of this repository.

6. correctness, holistic but tied to the key points:
   2 = the main (first) key point has coverage 2, contradiction is 0, and
       anything missing is a minor detail;
   1 = at least one key point has coverage >= 1 and the main point is not
       contradicted;
   0 = otherwise. A fluent, plausible answer that conveys no key point is 0.

Do not reward length. Judge only against the REFERENCE, not your own beliefs
about the repository.

Example A
QUESTION: Why was retry logic moved into a shared helper?
REFERENCE: To remove duplicated backoff code from the HTTP and gRPC clients so
both use one configurable policy.
MODEL ANSWER: The change improves maintainability and makes the code cleaner
and easier to extend in the future.
-> key_points: ["removes duplicated backoff code from the HTTP and gRPC
clients", "both clients share one configurable retry policy"], coverage [0, 0],
contradiction 0, unsupported_specifics 0, specificity 0, correctness 0
(generic; conveys neither point).

Example B
QUESTION: What does this change add to the CLI?
REFERENCE: A --dry-run flag that prints the planned file operations without
writing anything, implemented in cli/run.py.
MODEL ANSWER: It adds an option to preview what the command would do before
it actually modifies files, via a new flag in commands.py.
-> key_points: ["adds a dry-run/preview flag", "prints planned operations
without writing"], coverage [2, 1], contradiction 0, unsupported_specifics 1
(commands.py), specificity 2, correctness 2.

Respond with JSON only:
{"key_points": ["..."], "coverage": [0|1|2, ...], "contradiction": 0|1,
 "unsupported_specifics": 0|1|2, "specificity": 0|1|2, "correctness": 0|1|2,
 "rationale": "<one sentence>"}"""


def _parse_keypoint(content: str) -> Optional[Dict[str, Any]]:
    try:
        out = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return None
    try:
        kps = [str(k) for k in out["key_points"]]
        cov = [int(c) for c in out["coverage"]]
        contra = int(out["contradiction"])
        unsup = int(out["unsupported_specifics"])
        spec = int(out["specificity"])
        corr = int(out["correctness"])
    except (KeyError, TypeError, ValueError):
        return None
    if (not kps or len(kps) != len(cov) or len(kps) > 6
            or any(c not in (0, 1, 2) for c in cov)
            or contra not in (0, 1) or unsup not in (0, 1, 2)
            or spec not in (0, 1, 2) or corr not in (0, 1, 2)):
        return None
    return {
        "correctness": corr,
        "kp_recall": sum(cov) / (2 * len(cov)),
        "contradiction": contra,
        "unsupported_specifics": unsup,
        "specificity": spec,
        "key_points": kps,
        "coverage": cov,
        "rationale": str(out.get("rationale", "")),
    }


_KEYPOINT_FIELDS = ["item_id", "repo", "question", "reference_answer",
                    "model_answer", "correctness", "kp_recall", "contradiction",
                    "unsupported_specifics", "specificity", "key_points",
                    "coverage", "rationale"]


def _keypoint_row(cid: str, row: Dict[str, str],
                  j: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    out = {
        "item_id": cid,
        "repo": row.get("repo", ""),
        "question": row.get("question", ""),
        "reference_answer": row.get("reference_answer", ""),
        "model_answer": row.get("model_answer", ""),
    }
    if j is None:
        out.update({k: "" for k in _KEYPOINT_FIELDS if k not in out})
        return out
    out.update({
        "correctness": str(j["correctness"]),
        "kp_recall": f"{j['kp_recall']:.3f}",
        "contradiction": str(j["contradiction"]),
        "unsupported_specifics": str(j["unsupported_specifics"]),
        "specificity": str(j["specificity"]),
        "key_points": " | ".join(j["key_points"]),
        "coverage": " ".join(str(c) for c in j["coverage"]),
        "rationale": j["rationale"],
    })
    return out


def _keypoint_summary(js: List[Dict[str, Any]]) -> None:
    n = len(js)
    if not n:
        return
    corr = [j["correctness"] for j in js]
    spec = [j["specificity"] for j in js]
    halluc = sum(1 for j in js
                 if j["contradiction"] or j["unsupported_specifics"] == 2)
    print(f"correctness: 2={corr.count(2)} ({corr.count(2)/n:.0%})  "
          f"1={corr.count(1)} ({corr.count(1)/n:.0%})  "
          f"0={corr.count(0)} ({corr.count(0)/n:.0%})  mean={sum(corr)/n:.3f}")
    print(f"key-point recall: {sum(j['kp_recall'] for j in js)/n:.3f}")
    print(f"contradiction: {sum(j['contradiction'] for j in js)/n:.0%}  "
          f"hallucination (contradiction or built on invented specifics): "
          f"{halluc/n:.0%}")
    print(f"specificity: generic={spec.count(0)/n:.0%}  "
          f"topic={spec.count(1)/n:.0%}  concrete={spec.count(2)/n:.0%}")


# --- correctness rubric (default; mirrors evaluation/llm_judge_qa.py) -------- #

def _parse_correctness(content: str) -> Optional[Dict[str, Any]]:
    try:
        out = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return None
    try:
        c, g = int(out["correctness"]), int(out["grounding"])
    except (KeyError, TypeError, ValueError):
        return None
    if c not in (0, 1, 2) or g not in (0, 1):
        return None
    return {"correctness": c, "grounding": g,
            "rationale": str(out.get("rationale", ""))}


def _correctness_row(cid: str, row: Dict[str, str],
                     j: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    corr_col = next(c for c in _SHEET_FIELDNAMES if c.startswith("correctness"))
    grnd_col = next(c for c in _SHEET_FIELDNAMES if c.startswith("grounding"))
    return {
        "item_id": cid,
        "repo": row.get("repo", ""),
        "question": row.get("question", ""),
        "reference_answer": row.get("reference_answer", ""),
        "model_answer": row.get("model_answer", ""),
        corr_col: ("" if j is None else str(j["correctness"])),
        grnd_col: ("" if j is None else str(j["grounding"])),
        "notes": ("" if j is None else j["rationale"]),
    }


def _correctness_summary(js: List[Dict[str, Any]]) -> None:
    n = len(js)
    if not n:
        return
    corr = [j["correctness"] for j in js]
    grnd = [j["grounding"] for j in js]
    print(f"correctness: 2={corr.count(2)} ({corr.count(2)/n:.0%})  "
          f"1={corr.count(1)} ({corr.count(1)/n:.0%})  "
          f"0={corr.count(0)} ({corr.count(0)/n:.0%})  mean={sum(corr)/n:.2f}")
    print(f"grounding:   repo-specific={sum(grnd)}/{n} ({sum(grnd)/n:.0%})")


RUBRICS: Dict[str, Dict[str, Any]] = {
    "correctness": {
        "system_prompt": SYSTEM_PROMPT,
        "user_prompt": build_user_prompt,
        "parse": _parse_correctness,
        "fieldnames": _SHEET_FIELDNAMES,
        "row_writer": _correctness_row,
        "summary": _correctness_summary,
    },
    "answerability": {
        "system_prompt": ANSWERABILITY_SYSTEM,
        "user_prompt": _answerability_user_prompt,
        "parse": _parse_answerability,
        "fieldnames": ["item_id", "repo", "question", "reference_answer",
                       "answerable", "rationale"],
        "row_writer": _answerability_row,
        "summary": _answerability_summary,
    },
    "quality": {
        "system_prompt": QUALITY_SYSTEM,
        "user_prompt": _quality_user_prompt,
        "parse": _parse_quality,
        "fieldnames": ["item_id", "repo", "question", "reference_answer",
                       "model_answer", "quality", "grounding", "rationale"],
        "row_writer": _quality_row,
        "summary": _quality_summary,
    },
    "keypoint": {
        "system_prompt": KEYPOINT_SYSTEM,
        "user_prompt": _quality_user_prompt,
        "parse": _parse_keypoint,
        "fieldnames": _KEYPOINT_FIELDS,
        "row_writer": _keypoint_row,
        "summary": _keypoint_summary,
    },
}

DEFAULT_RUBRIC = "correctness"


# --------------------------------------------------------------------------- #
# Input loader (CSV blind sheet OR records JSONL) -> common row dict
# --------------------------------------------------------------------------- #

def _rows_from_sheet(path: Path) -> List[Dict[str, str]]:
    with path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fns = list(reader.fieldnames or [])
        q_col = next((c for c in fns if c.startswith("question")), "question")
        ref_col = next((c for c in fns if c.startswith("reference")),
                       "reference_answer")
        ans_col = next((c for c in fns if c.startswith("model_answer")),
                       "model_answer")
        repo_col = next((c for c in fns if c == "repo" or c.startswith("repo")),
                        "repo")
        out: List[Dict[str, str]] = []
        for row in reader:
            out.append({
                "item_id": row["item_id"],
                "repo": (row.get(repo_col) or "").strip(),
                "question": (row.get(q_col) or "").strip(),
                "reference_answer": (row.get(ref_col) or "").strip(),
                "model_answer": (row.get(ans_col) or "").strip(),
            })
    return out


def _rows_from_records(path: Path) -> List[Dict[str, str]]:
    """Normalize records_qa_scored.jsonl rows (prefix/target/prediction)."""
    out: List[Dict[str, str]] = []
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            question = str(r.get("prefix") or r.get("question") or "").strip()
            reference = str(r.get("target") or r.get("reference_answer")
                            or "").strip()
            answer = str(r.get("prediction") or r.get("model_answer")
                         or "").strip()
            if not question or not reference or not answer:
                continue
            item_id = str(r.get("item_id") or f"R{i:06d}")
            out.append({
                "item_id": item_id,
                "repo": str(r.get("repo_id") or r.get("repo") or "").strip(),
                "question": question,
                "reference_answer": reference,
                "model_answer": answer,
            })
    return out


def load_items(args) -> List[Dict[str, str]]:
    if args.records:
        rows = _rows_from_records(Path(args.records))
        src = f"records {args.records}"
    else:
        rows = _rows_from_sheet(Path(args.sheet))
        src = f"sheet {args.sheet}"
    print(f"[load] {len(rows)} items from {src}")

    if args.sample and args.sample > 0 and args.sample < len(rows):
        rng = random.Random(args.seed)
        rows = rng.sample(rows, args.sample)
        rows.sort(key=lambda r: r["item_id"])
        print(f"[load] randomly sampled {len(rows)} items (seed={args.seed})")
    return rows


# --------------------------------------------------------------------------- #
# Manifest / meta helpers
# --------------------------------------------------------------------------- #

def _manifest_path(work_dir: Path) -> Path:
    return work_dir / "manifest.json"


def _meta_path(work_dir: Path) -> Path:
    return work_dir / "requests_meta.jsonl"


def _load_manifest(work_dir: Path) -> Dict[str, Any]:
    p = _manifest_path(work_dir)
    if not p.is_file():
        raise SystemExit(f"No manifest at {p}. Run `submit` first.")
    return json.loads(p.read_text(encoding="utf-8"))


def _save_manifest(work_dir: Path, manifest: Dict[str, Any]) -> None:
    _manifest_path(work_dir).write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )


def _load_meta(work_dir: Path) -> Dict[str, Dict[str, Any]]:
    meta: Dict[str, Dict[str, Any]] = {}
    with _meta_path(work_dir).open(encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            meta[rec["custom_id"]] = rec
    return meta


# --------------------------------------------------------------------------- #
# Request body
# --------------------------------------------------------------------------- #

def build_request_body(row: Dict[str, str], args) -> Dict[str, Any]:
    rubric = RUBRICS[getattr(args, "rubric", DEFAULT_RUBRIC)]
    body: Dict[str, Any] = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": rubric["system_prompt"]},
            {"role": "user", "content": rubric["user_prompt"](row)},
        ],
        "response_format": {"type": "json_object"},
        "max_completion_tokens": args.max_completion_tokens,
    }
    if args.reasoning_effort and args.reasoning_effort.lower() != "none":
        body["reasoning_effort"] = args.reasoning_effort
    return body


# --------------------------------------------------------------------------- #
# submit
# --------------------------------------------------------------------------- #

def cmd_submit(args) -> None:
    work_dir = Path(args.work_dir)
    req_dir = work_dir / "requests"
    req_dir.mkdir(parents=True, exist_ok=True)

    rows = load_items(args)
    if not rows:
        raise SystemExit("[submit] no items to judge.")

    # Write request JSONL shards + a parallel meta JSONL (custom_id -> row).
    shards: List[Dict[str, Any]] = []
    meta_f = _meta_path(work_dir).open("w", encoding="utf-8")
    shard_idx = 0
    cur_path: Optional[Path] = None
    cur_f = None
    cur_count = 0
    cur_bytes = 0

    def _open_shard(idx: int):
        p = req_dir / f"requests_{idx:04d}.jsonl"
        return p, p.open("w", encoding="utf-8")

    def _close_shard():
        nonlocal cur_f
        if cur_f is not None:
            cur_f.close()
            shards.append({"shard": shard_idx, "path": str(cur_path),
                           "n_requests": cur_count})

    total = 0
    for row in rows:
        custom_id = row["item_id"]
        body = build_request_body(row, args)
        line = json.dumps({
            "custom_id": custom_id,
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": body,
        }) + "\n"
        encoded = line.encode("utf-8")

        if (cur_f is None or cur_count >= args.max_requests_per_batch
                or cur_bytes + len(encoded) > args.max_batch_file_bytes):
            _close_shard()
            shard_idx = len(shards)
            cur_path, cur_f = _open_shard(shard_idx)
            cur_count = 0
            cur_bytes = 0

        cur_f.write(line)
        cur_bytes += len(encoded)
        cur_count += 1

        meta_f.write(json.dumps({"custom_id": custom_id, **row}) + "\n")
        total += 1

    _close_shard()
    meta_f.close()

    print(f"[submit] prepared {total} requests across {len(shards)} shard(s) "
          f"in {req_dir}")

    base_manifest = {
        "model": args.model,
        "rubric": getattr(args, "rubric", DEFAULT_RUBRIC),
        "reasoning_effort": args.reasoning_effort,
        "source": (f"records:{args.records}" if args.records
                   else f"sheet:{args.sheet}"),
        "sample": args.sample,
        "seed": args.seed,
        "n_requests": total,
        "shards": shards,
    }

    if args.dry_run:
        print(f"[dry-run] would create {len(shards)} batch(es) for {total} "
              f"items (model={args.model}). No API calls made.")
        _save_manifest(work_dir, {**base_manifest, "dry_run": True,
                                  "batches": []})
        return

    client = _judge_client()
    batches: List[Dict[str, Any]] = []
    for sh in shards:
        path = Path(sh["path"])
        print(f"[submit] uploading {path.name} ({sh['n_requests']} requests)...")
        with path.open("rb") as fh:
            up = client.files.create(file=fh, purpose="batch")
        batch = client.batches.create(
            input_file_id=up.id,
            endpoint="/v1/chat/completions",
            completion_window="24h",
            metadata={
                "purpose": "code2lora-qa-judge",
                "shard": str(sh["shard"]),
                "model": args.model,
            },
        )
        print(f"[submit]   -> batch {batch.id} (status={batch.status})")
        batches.append({
            "shard": sh["shard"],
            "input_file_id": up.id,
            "batch_id": batch.id,
            "n_requests": sh["n_requests"],
        })

    _save_manifest(work_dir, {**base_manifest, "dry_run": False,
                              "batches": batches})
    print(f"[submit] created {len(batches)} batch(es). Manifest: "
          f"{_manifest_path(work_dir)}")
    print("[submit] next: poll for completion, then fetch.")


# --------------------------------------------------------------------------- #
# poll
# --------------------------------------------------------------------------- #

def cmd_poll(args) -> None:
    work_dir = Path(args.work_dir)
    manifest = _load_manifest(work_dir)
    if manifest.get("dry_run"):
        raise SystemExit("Manifest is from a --dry-run submit; nothing to poll.")
    client = _judge_client()

    while True:
        all_terminal = True
        updated = False
        for b in manifest["batches"]:
            batch = client.batches.retrieve(b["batch_id"])
            b["status"] = batch.status
            rc = getattr(batch, "request_counts", None)
            b["output_file_id"] = getattr(batch, "output_file_id", None)
            b["error_file_id"] = getattr(batch, "error_file_id", None)
            counts = ""
            if rc is not None:
                counts = (f" ({rc.completed}/{rc.total} done, "
                          f"{rc.failed} failed)")
            print(f"[poll] batch {b['batch_id']}: {batch.status}{counts}")
            if batch.status not in _TERMINAL:
                all_terminal = False
            updated = True
        if updated:
            _save_manifest(work_dir, manifest)
        if all_terminal or not args.wait:
            break
        print(f"[poll] waiting {args.interval}s ...")
        time.sleep(args.interval)

    done = sum(1 for b in manifest["batches"] if b.get("status") == "completed")
    print(f"[poll] {done}/{len(manifest['batches'])} batch(es) completed.")


# --------------------------------------------------------------------------- #
# fetch
# --------------------------------------------------------------------------- #

def cmd_fetch(args) -> None:
    work_dir = Path(args.work_dir)
    out_path = Path(args.out)
    manifest = _load_manifest(work_dir)
    if manifest.get("dry_run"):
        raise SystemExit("Manifest is from a --dry-run submit; nothing to fetch.")
    model = manifest.get("model", args.model)
    rubric_name = manifest.get("rubric", DEFAULT_RUBRIC)
    rubric = RUBRICS[rubric_name]
    parse = rubric["parse"]
    client = _judge_client()
    meta = _load_meta(work_dir)

    judgments: Dict[str, Dict[str, Any]] = {}
    fail_path = work_dir / "failures.jsonl"
    fail_f = fail_path.open("w", encoding="utf-8")
    n_fail = 0

    for b in manifest["batches"]:
        batch = client.batches.retrieve(b["batch_id"])
        if batch.status != "completed":
            print(f"[fetch] skip batch {b['batch_id']} (status={batch.status})")
            continue
        out_id = getattr(batch, "output_file_id", None)
        if not out_id:
            print(f"[fetch] batch {b['batch_id']} has no output file; skip")
            continue
        text = client.files.content(out_id).text
        for line in text.splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            cid = rec.get("custom_id")
            resp = rec.get("response") or {}
            err = rec.get("error")
            if cid is None or err is not None or resp.get("status_code") != 200:
                n_fail += 1
                fail_f.write(json.dumps({"custom_id": cid, "error": err,
                                         "status": resp.get("status_code")}) + "\n")
                continue
            try:
                content = resp["body"]["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError):
                n_fail += 1
                fail_f.write(json.dumps({"custom_id": cid,
                                         "error": "no content"}) + "\n")
                continue
            j = parse(content)
            if j is None:
                n_fail += 1
                fail_f.write(json.dumps({"custom_id": cid,
                                         "error": "unparseable/out-of-range",
                                         "content": (content or "")[:500]}) + "\n")
                continue
            judgments[cid] = j
    fail_f.close()

    # Write filled CSV (schema depends on the rubric) in meta/sheet order.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = rubric["fieldnames"]
    row_writer = rubric["row_writer"]
    ordered_ids = list(meta.keys())
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for cid in ordered_ids:
            w.writerow(row_writer(cid, meta[cid], judgments.get(cid)))

    raw_path = out_path.with_suffix(".jsonl")
    with raw_path.open("w", encoding="utf-8") as f:
        for cid in ordered_ids:
            j = judgments.get(cid)
            if j is None:
                continue
            f.write(json.dumps({"item_id": cid, **j,
                                "judge_model": model}) + "\n")

    js = [judgments[c] for c in ordered_ids if c in judgments]
    n = len(js)
    print(f"\n[fetch] wrote {out_path} and {raw_path}")
    print(f"[fetch] rubric={rubric_name}  judged ok={n}, failed/missing={n_fail}")
    rubric["summary"](js)
    if n_fail:
        print(f"[fetch] failure details: {fail_path}")


# --------------------------------------------------------------------------- #
# run (submit -> poll --wait -> fetch)
# --------------------------------------------------------------------------- #

def cmd_run(args) -> None:
    cmd_submit(args)
    if args.dry_run:
        return
    args.wait = True
    cmd_poll(args)
    cmd_fetch(args)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _add_common_submit_args(p: argparse.ArgumentParser) -> None:
    src = p.add_mutually_exclusive_group()
    src.add_argument("--sheet", default=DEFAULT_SHEET,
                     help="blind annotation CSV (question/reference/model answer)")
    src.add_argument("--records", default=None,
                     help="records_qa_scored.jsonl (prefix/target/prediction); "
                          "overrides --sheet when given")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--rubric", default=DEFAULT_RUBRIC, choices=list(RUBRICS),
                   help="judging rubric: correctness (default; 0/1/2 + "
                        "grounding, score_human_eval-compatible), answerability "
                        "(answerable-without-diff 0/1), quality (1-10 + "
                        "grounding), or keypoint (decomposed: key-point "
                        "coverage, contradiction, invented specifics, "
                        "specificity, 0/1/2 correctness)")
    p.add_argument("--reasoning-effort", default="medium",
                   help="gpt-5 family reasoning effort: none|low|medium|high|xhigh "
                        "('none' omits the param entirely)")
    p.add_argument("--max-completion-tokens", type=int, default=2048)
    p.add_argument("--sample", type=int, default=0,
                   help="randomly judge only N items (0 = all)")
    p.add_argument("--seed", type=int, default=13,
                   help="RNG seed for --sample")
    p.add_argument("--max-requests-per-batch", type=int,
                   default=MAX_REQUESTS_PER_BATCH)
    p.add_argument("--max-batch-file-bytes", type=int,
                   default=MAX_BATCH_FILE_BYTES)
    p.add_argument("--dry-run", action="store_true",
                   help="build shards + manifest only; no uploads/API calls")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_sub = sub.add_parser("submit", help="build + upload requests, create batches")
    p_sub.add_argument("--work-dir", required=True)
    _add_common_submit_args(p_sub)
    p_sub.set_defaults(func=cmd_submit)

    p_poll = sub.add_parser("poll", help="check / wait on batch status")
    p_poll.add_argument("--work-dir", required=True)
    p_poll.add_argument("--wait", action="store_true",
                        help="loop until all batches reach a terminal state")
    p_poll.add_argument("--interval", type=int, default=60,
                        help="seconds between polls when --wait")
    p_poll.set_defaults(func=cmd_poll)

    p_fetch = sub.add_parser("fetch", help="download outputs -> filled CSV + JSONL")
    p_fetch.add_argument("--work-dir", required=True)
    p_fetch.add_argument("--out", required=True,
                         help="filled CSV path (a sibling .jsonl is also written)")
    p_fetch.add_argument("--model", default=DEFAULT_MODEL,
                         help="only used to label the raw JSONL if the manifest "
                              "lacks a model field")
    p_fetch.set_defaults(func=cmd_fetch)

    p_run = sub.add_parser("run", help="submit -> poll --wait -> fetch")
    p_run.add_argument("--work-dir", required=True)
    p_run.add_argument("--out", required=True)
    p_run.add_argument("--interval", type=int, default=60)
    _add_common_submit_args(p_run)
    p_run.set_defaults(func=cmd_run)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
