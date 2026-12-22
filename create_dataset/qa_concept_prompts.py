#!/usr/bin/env python3
"""Shared prompt definitions for the conceptual/understanding QA framing.

Used by both the synchronous Stage-A probe generator
(``create_dataset/generate_qa_concept.py``) and the batch generator
(``create_dataset/generate_qna_batch.py --framing concept``) so there is a
single source of truth for the conceptual rubric.

The conceptual framing tests whether the Code2LoRA adapter UNDERSTANDS a repo's
change at a high level (purpose, capability, behaviour shift, design rationale,
usage) rather than whether it can recite exact tokens. ``--neutral`` appends an
anti-leak rule so the question cannot reveal the chosen approach.
"""
from __future__ import annotations

from typing import List

CONCEPT_CATEGORIES = [
    "purpose",          # overall purpose/intent of the change
    "capability",       # new capability/behaviour it enables, conceptually
    "behavior_shift",   # how the software behaves differently now, conceptually
    "design_rationale", # why the change was approached/structured this way
    "usage_concept",    # conceptually when/why a developer would use it
]

# Priority order when a commit gets fewer than the full set (small diffs).
CONCEPT_PRIORITY = [
    "purpose",
    "design_rationale",
    "behavior_shift",
    "capability",
    "usage_concept",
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

# Appended in --neutral mode: forbids the question from leaking the answer.
NEUTRAL_RULE = (
    "\n\nANTI-LEAK RULE (critical): The QUESTION must be NEUTRAL and must NOT "
    "state, name, paraphrase, or hint at the specific decision, approach, "
    "mechanism, component, or option the change actually chose. A reader who "
    "has NOT seen the diff must be unable to guess the answer from the question "
    "alone. Never use 'why X rather than Y' framings that reveal X or Y. Put "
    "ALL specifics only in the ANSWER."
)


def concept_system_prompt(neutral: bool) -> str:
    return CONCEPT_SYSTEM + (NEUTRAL_RULE if neutral else "")


def concept_select_categories(n: int) -> List[str]:
    """Pick ``n`` conceptual categories by priority, in canonical order."""
    n = max(1, min(n, len(CONCEPT_PRIORITY)))
    chosen = set(CONCEPT_PRIORITY[:n])
    return [c for c in CONCEPT_CATEGORIES if c in chosen]


def concept_user_prompt(repo_id: str, commit_sha: str, diff: str,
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
