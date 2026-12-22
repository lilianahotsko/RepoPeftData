#!/usr/bin/env python3
"""Stage A control: frozen base model (NO adapter) answers the QA questions.

Loads the plain base LLM (no LoRA, no GRU) and answers each question using the
*identical* tokenization + greedy-generation path as
``run_code2lora_gru_v2_eval.py`` (imported helpers), so the only difference
from the adapter arm is the absence of the injected LoRA. Writes a predictions
JSONL in the same schema (repo_id, commit_sha, prefix, target, prediction).

This is the decisive control: if the adapter arm does not beat this base arm,
the apparent QA signal is world-knowledge / question phrasing, not repo
knowledge stored in the adapter.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from evaluation.run_code2lora_gru_v2_eval import (  # noqa: E402
    DEFAULT_BASE_MODEL,
    _generate_batch,
    _get_bos_id,
    _prepare_prefix_ids,
)


def _load_restrict(path: str | None) -> set | None:
    if not path:
        return None
    rk = set()
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            rk.add((r["repo_id"], r["commit_sha"]))
    return rk


def _read_qnas(qna_parquet: Path, restrict: set | None) -> List[Dict]:
    tbl = pq.read_table(qna_parquet, columns=["repo_id", "commit_sha", "prefix",
                                              "target", "task"])
    out = []
    for r in tbl.to_pylist():
        if restrict is not None and (r["repo_id"], r["commit_sha"]) not in restrict:
            continue
        out.append(r)
    return out


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qnas-dir", required=True)
    ap.add_argument("--suites", nargs="+", default=["cr_test", "ir_test"])
    ap.add_argument("--restrict-keys", default=None)
    ap.add_argument("--out-prefix", required=True,
                    help="writes {out_prefix}_{suite}.jsonl")
    ap.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--max-input-tokens", type=int, default=4096)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--method-label", default="base_no_adapter")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device if (args.device != "cuda"
                          or torch.cuda.is_available()) else "cpu")
    print(f"[base] loading {args.base_model}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2", device_map={"": device},
    )
    model.eval()
    bos_id = _get_bos_id(tok)
    restrict = _load_restrict(args.restrict_keys)

    for suite in args.suites:
        qp = Path(args.qnas_dir) / "qna" / f"{suite}.parquet"
        if not qp.is_file():
            print(f"[base] skip {suite}: no {qp}", flush=True)
            continue
        rows = _read_qnas(qp, restrict)
        print(f"[base] suite={suite}: {len(rows)} qnas", flush=True)
        out_path = Path(f"{args.out_prefix}_{suite}.jsonl")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w") as fh:
            for i in range(0, len(rows), args.batch_size):
                batch = rows[i:i + args.batch_size]
                inputs = [_prepare_prefix_ids(tok, r["prefix"],
                          args.max_input_tokens, bos_id) for r in batch]
                preds = _generate_batch(model, tok, device, inputs,
                                        args.max_new_tokens)
                for r, pred in zip(batch, preds):
                    fh.write(json.dumps({
                        "method": args.method_label,
                        "repo_id": r["repo_id"],
                        "commit_sha": r["commit_sha"],
                        "prefix": r["prefix"],
                        "augmented_prompt": r["prefix"],
                        "target": r["target"],
                        "prediction": pred,
                    }, ensure_ascii=False) + "\n")
                fh.flush()
        print(f"[base] wrote {len(rows)} preds -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
