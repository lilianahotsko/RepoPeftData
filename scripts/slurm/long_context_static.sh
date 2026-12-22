#!/bin/bash
#SBATCH --job-name=long_ctx
#SBATCH --output=slurm_logs/long_ctx_%A_%a.out
#SBATCH --error=slurm_logs/long_ctx_%A_%a.err
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --account=rrg-yuntian

# Same-backbone long-context baseline (static track): the pretrained
# Qwen2.5-Coder-1.5B with its 32K window filled by repository code, ranked by
# the RAG retriever (512-token windows) and laid out in the native repo_fim
# format, under the same decode-time sentinel ban and un-truncated prefix as the
# main RAG row. Repositories with fewer chunks than k are included whole.
#
#   0/1  k=28 (<=14,336 retrieved tokens), max input 16,384   (cr/ir)
#   2/3  k=56 (<=28,672 retrieved tokens), max input 32,768   (cr/ir)
#
#   sbatch --array=0-3 scripts/slurm/long_context_static.sh

set -euo pipefail
source scripts/slurm/common.sh
mkdir -p slurm_logs

export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$SCRATCH/REPO_DATASET/.hf_cache}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/hub}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

OUT_DIR="${OUT_DIR:-/project/6095632/lhotsko/LONG_CONTEXT_STATIC}"
SPLITS_DIR="${SPLITS_DIR:-$SCRATCH/REPO_DATASET}"
CACHE_DIR="$SCRATCH/RAG_CHUNK_CACHE"
mkdir -p "$OUT_DIR"

TASK="${SLURM_ARRAY_TASK_ID:-0}"
case "$((TASK % 2))" in
    0) SPLIT=cr_test ;;
    1) SPLIT=ir_test ;;
esac
case "$((TASK / 2))" in
    0) TOP_K=28; MAX_IN=16384; TAG=16k ;;
    1) TOP_K=56; MAX_IN=32768; TAG=32k ;;
    *) echo "[error] bad SLURM_ARRAY_TASK_ID" >&2; exit 1 ;;
esac

OUT_JSON="$OUT_DIR/pretrained_longctx${TAG}_k${TOP_K}_repo_fim_${SPLIT}.json"

echo "===== Long-context (static) task=${TASK} k=${TOP_K} max_in=${MAX_IN} split=${SPLIT} ====="
echo "Out json : $OUT_JSON"
echo "Start    : $(date)"
nvidia-smi -L || true

python baselines/rag/test_rag.py \
    --splits-dir "$SPLITS_DIR" \
    --cache-dir "$CACHE_DIR" \
    --split "$SPLIT" \
    --top-k "$TOP_K" \
    --max-input-tokens "$MAX_IN" \
    --max-new-tokens 128 \
    --prompt-format repo_fim \
    --output "$OUT_JSON"

echo "Done: $(date)"
