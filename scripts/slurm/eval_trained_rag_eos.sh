#!/bin/bash
#SBATCH --job-name=trained_rag_eos
#SBATCH --output=slurm_logs/trained_rag_eos_%A_%a.out
#SBATCH --error=slurm_logs/trained_rag_eos_%A_%a.err
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --account=def-yuntian

# "Trained + RAG" rows of the RAG-budget table on the EOS-retrained static
# checkpoints (scripts/slurm/retrain_static_eos.sh), with the same retrieval
# setting as the published rows (RAG_CHUNK_CACHE_256, k=5).
#
#   0 FFT cr_test / 1 FFT ir_test / 2 sLoRA cr_test / 3 sLoRA ir_test
#
#   sbatch --array=0-3 --dependency=afterok:<static_eos>_0:<static_eos>_1 \
#       scripts/slurm/eval_trained_rag_eos.sh

set -euo pipefail
source scripts/slurm/common.sh
mkdir -p slurm_logs

export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$SCRATCH/REPO_DATASET/.hf_cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

EOS_ROOT="${EOS_ROOT:-/project/6095632/lhotsko/STATIC_EOS}"
OUT_DIR="${OUT_DIR:-$EOS_ROOT/results}"
CACHE_DIR="${CACHE_DIR:-$SCRATCH/RAG_CHUNK_CACHE_256}"
TOP_K="${TOP_K:-5}"
mkdir -p "$OUT_DIR"

TASK="${SLURM_ARRAY_TASK_ID:-0}"
case "$((TASK % 2))" in
    0) SPLIT=cr_test ;;
    1) SPLIT=ir_test ;;
esac

echo "===== trained+RAG (EOS) task ${TASK} split=${SPLIT} k=${TOP_K}  $(date) ====="
if [ "$TASK" -lt 2 ]; then
    python baselines/finetuned/test_finetuned.py \
        --model-path "$EOS_ROOT/FFT_EOS/final" \
        --splits-dir "$SPLITS_DIR" --split "$SPLIT" \
        --rag-cache-dir "$CACHE_DIR" --top-k "$TOP_K" \
        --output "$OUT_DIR/fft_eos_rag256_k${TOP_K}_${SPLIT}.json"
else
    python baselines/single_lora/test_single_lora.py \
        --adapter "$EOS_ROOT/SINGLE_LORA_R16_TUNED_EOS/adapter" \
        --splits-dir "$SPLITS_DIR" --split "$SPLIT" \
        --rag-cache-dir "$CACHE_DIR" --top-k "$TOP_K" \
        --output "$OUT_DIR/single_lora_r16_tuned_eos_rag256_k${TOP_K}_${SPLIT}.json"
fi
echo "Done: $(date)"
