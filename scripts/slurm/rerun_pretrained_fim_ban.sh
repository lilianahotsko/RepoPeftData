#!/bin/bash
#SBATCH --job-name=pretrained_ban
#SBATCH --output=slurm_logs/pretrained_ban_%A_%a.out
#SBATCH --error=slurm_logs/pretrained_ban_%A_%a.err
#SBATCH --time=05:00:00
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --account=def-yuntian

# Pretrained Qwen2.5-Coder-1.5B under the same decode-time FIM-token ban
# (bad_words_ids) used by the calibrated RAG / DRC rows, so the backbone
# reference is decoded identically to the context baselines.
#
# Array layout (6 tasks):
#   0-3 -> commit-derived OOD (ood_test), 4 shards, full prefix
#          (run_baselines_v2.py always applies the ban; settings match
#          rag_rebuttal_ood / drc_rebuttal_ood)
#   4   -> static cr_test  (test_qwen_coder.py --ban-fim-tokens)
#   5   -> static ir_test
#
# Submit:
#   sbatch --array=0-5 scripts/slurm/rerun_pretrained_fim_ban.sh
# Merge OOD shards afterwards:
#   python evaluation/merge_eval_shards.py --input-dir $CKPT_DIR/BASELINES_V2/pretrained_ban_ood --auto-detect

set -euo pipefail
source scripts/slurm/common.sh
mkdir -p slurm_logs

export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$SCRATCH/REPO_DATASET/.hf_cache}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/hub}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

OOD_OUT="${OOD_OUT:-$CKPT_DIR/BASELINES_V2/pretrained_ban_ood}"
STATIC_OUT="${STATIC_OUT:-$SCRATCH/PRETRAINED_V1_FIM_BAN}"
QNA_DIR="${QNA_DIR:-$SCRATCH/REPO_DATASET/code2lora_snapshots_hf/qna}"

IDX="${SLURM_ARRAY_TASK_ID:-0}"
echo "===== pretrained_ban task ${IDX}  start $(date) ====="
nvidia-smi -L || true

if [ "$IDX" -le 3 ]; then
    mkdir -p "$OOD_OUT"
    python evaluation/run_baselines_v2.py \
        --method pretrained \
        --qna-dir "$QNA_DIR" \
        --suites ood_test \
        --output-dir "$OOD_OUT" \
        --max-input-tokens 4096 \
        --max-new-tokens 64 \
        --batch-size 8 \
        --qnas-per-commit-limit 8 \
        --bootstrap 5000 \
        --shard-i "$IDX" --num-shards 4 \
        --predictions-out "$OOD_OUT/pretrained_ban_ood_test_shard${IDX}of4.jsonl"
else
    case "$IDX" in
        4) SPLIT=cr_test ;;
        5) SPLIT=ir_test ;;
        *) echo "[error] bad task $IDX" >&2; exit 1 ;;
    esac
    mkdir -p "$STATIC_OUT"
    python baselines/pretrained/test_qwen_coder.py \
        --splits-dir "$SPLITS_DIR" --split "$SPLIT" \
        --max-input-tokens 16384 \
        --ban-fim-tokens \
        --output "$STATIC_OUT/pretrained_${SPLIT}_fim_ban.json"
fi

echo "Done: $(date)"
