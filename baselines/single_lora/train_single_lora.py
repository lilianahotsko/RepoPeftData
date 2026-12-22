#!/usr/bin/env python3
"""
Single LoRA baseline: train ONE LoRA adapter on all training QnA pairs.
Same hyperparameters as per-repo LoRA (r=16, alpha=32) but trained on all repos.

Shows benefit of repo-specific vs generic adaptation.

Usage:
    python baselines/single_lora/train_single_lora.py
    python baselines/single_lora/train_single_lora.py --epochs 3 --lr 2e-4
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

TARGET_MARKER = "### Target:"
MODEL_NAME = "Qwen/Qwen2.5-Coder-1.5B"


class PrefixTargetDataCollator(DataCollatorForLanguageModeling):
    """Masks prefix labels; only compute loss on the target part."""

    def __init__(self, tokenizer, target_marker: str = TARGET_MARKER, max_length: int = 2048,
                 append_eos: bool = False, **kwargs):
        super().__init__(tokenizer=tokenizer, **kwargs)
        self.target_marker = target_marker
        self.max_length = max_length
        # pad_token == eos_token, so padding must be masked via attention_mask,
        # otherwise the appended EOS is masked out with the padding.
        self.eos_suffix = (tokenizer.eos_token or "") if append_eos else ""
        self.marker_tokens = tokenizer.encode(target_marker, add_special_tokens=False)
        self.marker_with_newline = tokenizer.encode(target_marker + "\n", add_special_tokens=False)

    def __call__(self, examples):
        if isinstance(examples[0], dict):
            formatted_texts = []
            for ex in examples:
                text = ex["prefix"] + "\n" + self.target_marker + "\n" + ex["target"] + self.eos_suffix
                formatted_texts.append(text)
            examples = formatted_texts

        if isinstance(examples[0], str):
            batch = self.tokenizer(
                examples, padding=True, truncation=True,
                max_length=self.max_length, return_tensors="pt",
            )
            labels = batch["input_ids"].clone()
            labels[batch["attention_mask"] == 0] = -100
            batch["labels"] = labels
        else:
            batch = super().__call__(examples)

        labels = batch["labels"]
        input_ids = batch["input_ids"]
        for i in range(len(labels)):
            token_ids = input_ids[i].tolist()
            idx = self._find_target_start(token_ids)
            if idx > 0:
                labels[i, :idx] = -100
        return batch

    def _find_target_start(self, token_ids: list[int]) -> int:
        for marker_tokens in [self.marker_tokens, self.marker_with_newline]:
            if not marker_tokens:
                continue
            for i in range(len(token_ids) - len(marker_tokens) + 1):
                if token_ids[i: i + len(marker_tokens)] == marker_tokens:
                    return i + len(marker_tokens)
        return 0


def load_all_training_pairs(
    splits_dir: Path,
    oracle_cache_dir: Path | None = None,
    max_oracle_tokens: int | None = None,
    tokenizer=None,
) -> list[dict]:
    """Load all QnA pairs from train.json.
    If *oracle_cache_dir* is given, prepend oracle context to each prefix.
    If *max_oracle_tokens* is set, compress oracle context to fit within that budget."""
    if oracle_cache_dir:
        from evaluation.oracle_utils import (
            load_oracle_cache, lookup_oracle_context,
            augment_prefix_with_oracle, augment_prefix_with_compressed_oracle,
        )

    path = splits_dir / "train.json"
    if not path.exists():
        raise FileNotFoundError(f"train.json not found at {splits_dir}")
    data = json.loads(path.read_text(encoding="utf-8"))
    repos = data.get("repositories", {})
    pairs = []
    n_augmented = 0
    use_compression = max_oracle_tokens is not None and tokenizer is not None
    for repo_name, r in repos.items():
        oracle_contexts = load_oracle_cache(oracle_cache_dir, repo_name) if oracle_cache_dir else {}
        for p in r.get("qna_pairs", []):
            prefix = p.get("prefix", "")
            target = p.get("target", "")
            if not prefix or not target:
                continue
            if target.lstrip().startswith(","):
                continue
            if oracle_contexts:
                oracle_code = lookup_oracle_context(oracle_contexts, p.get("metadata", {}))
                if oracle_code:
                    if use_compression:
                        prefix = augment_prefix_with_compressed_oracle(
                            prefix, oracle_code, tokenizer, max_oracle_tokens,
                        )
                    else:
                        prefix = augment_prefix_with_oracle(prefix, oracle_code)
                    n_augmented += 1
            pairs.append({"prefix": prefix, "target": target, "repo": repo_name})
    if oracle_cache_dir:
        tag = f" (compressed to {max_oracle_tokens} tokens)" if use_compression else ""
        print(f"  Oracle context{tag}: augmented {n_augmented}/{len(pairs)} pairs ({100*n_augmented/max(1,len(pairs)):.1f}%)")
    return pairs


def formatting_func(example: dict) -> str:
    return example["prefix"] + "\n" + TARGET_MARKER + "\n" + example["target"]


def main():
    default_dataset = os.path.join(
        os.environ.get("SCRATCH", os.path.expanduser("~/scratch")),
        "REPO_DATASET",
    )
    default_output = os.path.join(
        os.environ.get("SCRATCH", os.path.expanduser("~/scratch")),
        "TRAINING_CHECKPOINTS", "SINGLE_LORA",
    )

    ap = argparse.ArgumentParser(description="Train single LoRA on all training data")
    ap.add_argument("--splits-dir", type=str, default=default_dataset)
    ap.add_argument("--output-dir", type=str, default=default_output)
    ap.add_argument("--model-name", type=str, default=MODEL_NAME)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-seq-length", type=int, default=2048)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=128)
    ap.add_argument("--lora-dropout", type=float, default=0.0,
                    help="LoRA dropout (regularization that often helps when train loss "
                         "decouples from val loss after epoch 1).")
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--val-split", type=str, default="cr_val")
    ap.add_argument("--use-oracle", action="store_true",
                    help="Prepend oracle context to prefixes")
    ap.add_argument("--oracle-cache-dir", type=str, default=None)
    ap.add_argument("--max-oracle-tokens", type=int, default=None,
                    help="Compress oracle context to fit within this token budget (e.g. 6000)")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--no-eval", action="store_true",
                    help="Disable in-training eval (avoids OOM at long context)")
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--append-eos", action="store_true",
                    help="Append EOS to every target and train on it, so the adapter learns to stop.")
    args = ap.parse_args()

    splits_dir = Path(args.splits_dir).expanduser().resolve()

    oracle_cache_dir = None
    if args.use_oracle:
        from evaluation.oracle_utils import (
            get_default_oracle_cache_dir, load_oracle_cache,
            lookup_oracle_context, augment_prefix_with_oracle,
            augment_prefix_with_compressed_oracle,
        )
        oracle_cache_dir = Path(args.oracle_cache_dir or get_default_oracle_cache_dir()).expanduser().resolve()
        if not oracle_cache_dir.exists():
            raise FileNotFoundError(f"Oracle cache not found: {oracle_cache_dir}")
        print(f"Using oracle context from {oracle_cache_dir}")
        if args.max_oracle_tokens:
            print(f"  Compressing oracle context to {args.max_oracle_tokens} tokens")

    # Load tokenizer early (needed for oracle compression and later for model)
    print(f"Loading tokenizer: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)

    print("Loading training data...")
    train_pairs = load_all_training_pairs(
        splits_dir, oracle_cache_dir=oracle_cache_dir,
        max_oracle_tokens=args.max_oracle_tokens, tokenizer=tokenizer,
    )
    print(f"Loaded {len(train_pairs)} training pairs")

    val_path = splits_dir / f"{args.val_split}.json"
    val_pairs = []
    if val_path.exists():
        val_data = json.loads(val_path.read_text(encoding="utf-8"))
        for repo_name, r in val_data.get("repositories", {}).items():
            oracle_contexts = load_oracle_cache(oracle_cache_dir, repo_name) if oracle_cache_dir else {}
            for p in r.get("qna_pairs", []):
                prefix = p.get("prefix", "")
                target = p.get("target", "")
                if not prefix or not target or target.lstrip().startswith(","):
                    continue
                if oracle_contexts:
                    oracle_code = lookup_oracle_context(oracle_contexts, p.get("metadata", {}))
                    if oracle_code:
                        if args.max_oracle_tokens:
                            prefix = augment_prefix_with_compressed_oracle(
                                prefix, oracle_code, tokenizer, args.max_oracle_tokens,
                            )
                        else:
                            prefix = augment_prefix_with_oracle(prefix, oracle_code)
                val_pairs.append({"prefix": prefix, "target": target, "repo": repo_name})
    print(f"Loaded {len(val_pairs)} validation pairs")

    train_ds = Dataset.from_list(train_pairs)
    val_ds = Dataset.from_list(val_pairs) if val_pairs else None
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.truncation_side = "left"
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map={"": "cuda:0"},
    )

    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    data_collator = PrefixTargetDataCollator(
        tokenizer=tokenizer,
        target_marker=TARGET_MARKER,
        max_length=args.max_seq_length,
        append_eos=args.append_eos,
        mlm=False,
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1 if args.max_seq_length > 4096 else 8,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=20,
        eval_strategy="no" if args.no_eval else ("epoch" if val_ds else "no"),
        save_strategy="epoch",
        save_total_limit=3,
        load_best_model_at_end=False if args.no_eval else (True if val_ds else False),
        metric_for_best_model=None if args.no_eval else ("eval_loss" if val_ds else None),
        optim="adamw_torch",
        max_grad_norm=1.0,
        seed=args.seed,
        report_to="none" if args.no_wandb else "wandb",
        remove_unused_columns=False,
    )

    if not args.no_wandb:
        import wandb
        wandb.init(project="single-lora-baseline-REPOPEFTDATA", config=vars(args))

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        formatting_func=formatting_func,
        data_collator=data_collator,
        args=training_args,
    )

    print("\nTraining...")
    trainer.train()

    save_path = Path(args.output_dir) / "adapter"
    save_path.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(save_path))
    tokenizer.save_pretrained(str(save_path))
    print(f"\nSingle LoRA adapter saved to {save_path}")

    if not args.no_wandb:
        import wandb
        wandb.finish()


if __name__ == "__main__":
    main()
