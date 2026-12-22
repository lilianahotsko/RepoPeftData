#!/bin/bash
#SBATCH --job-name=rag_k_calib
#SBATCH --output=slurm_logs/rag_k_calib_%A_%a.out
#SBATCH --error=slurm_logs/rag_k_calib_%A_%a.err
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --account=rrg-yuntian

# Retrieval-depth sweep (appendix table-rag_k) under the calibrated
# context-injection configuration of the main RAG row: decode-time sentinel ban
# + un-truncated prefix (baselines/rag/test_rag.py) and the native repo_fim
# layout. The 512/k=3 cell is the existing main-table run
# ($SCRATCH/RAG_V1_FIM_BAN/rag_top3_repofim_*_fim_ban.json) and FFT+RAG is in
# $PROJECT/FFT_RAG_FIM_BAN_MARKER/fft_orig, so neither is rerun here.
#
#   pretrained + RAG, repo_fim:
#     0/1 512 k=5   2/3 512 k=10   4/5 256 k=5   6/7 256 k=10      (cr/ir)
#   sLoRA (SINGLE_LORA_R16_TUNED, the main-table sLoRA) + RAG, 256 k=5, marker:
#     8/9 plain   10/11 repo_fim                                     (cr/ir)
#
#   sbatch --array=0-11 scripts/slurm/rag_k_sweep_calibrated.sh

set -euo pipefail
source scripts/slurm/common.sh
mkdir -p slurm_logs

export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$SCRATCH/REPO_DATASET/.hf_cache}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/hub}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

OUT_DIR="${OUT_DIR:-/project/6095632/lhotsko/RAG_K_SWEEP_CALIB}"
SPLITS_DIR="${SPLITS_DIR:-$SCRATCH/REPO_DATASET}"
SLORA_ADAPTER="${SLORA_ADAPTER:-$CKPT_DIR/SINGLE_LORA_R16_TUNED/adapter}"
mkdir -p "$OUT_DIR"

TASK="${SLURM_ARRAY_TASK_ID:-0}"
case "$((TASK % 2))" in
    0) SPLIT=cr_test ;;
    1) SPLIT=ir_test ;;
esac

EXTRA=()
case "$((TASK / 2))" in
    0) CHUNK=512; TOP_K=5;  FMT=repo_fim; WHO=pretrained ;;
    1) CHUNK=512; TOP_K=10; FMT=repo_fim; WHO=pretrained ;;
    2) CHUNK=256; TOP_K=5;  FMT=repo_fim; WHO=pretrained ;;
    3) CHUNK=256; TOP_K=10; FMT=repo_fim; WHO=pretrained ;;
    4) CHUNK=256; TOP_K=5;  FMT=plain;    WHO=slora ;;
    5) CHUNK=256; TOP_K=5;  FMT=repo_fim; WHO=slora ;;
    *) echo "[error] bad SLURM_ARRAY_TASK_ID" >&2; exit 1 ;;
esac

if [ "$CHUNK" = 512 ]; then CACHE_DIR="$SCRATCH/RAG_CHUNK_CACHE"; else CACHE_DIR="$SCRATCH/RAG_CHUNK_CACHE_256"; fi
if [ "$WHO" = slora ]; then EXTRA=(--adapter "$SLORA_ADAPTER" --target-marker); fi

OUT_JSON="$OUT_DIR/${WHO}_rag${CHUNK}_k${TOP_K}_${FMT}_${SPLIT}.json"

echo "===== RAG sweep (calibrated) task=${TASK} who=${WHO} chunk=${CHUNK} k=${TOP_K} fmt=${FMT} split=${SPLIT} ====="
echo "Cache dir : $CACHE_DIR"
echo "Out json  : $OUT_JSON"
echo "Start     : $(date)"
nvidia-smi -L || true

python baselines/rag/test_rag.py \
    --splits-dir "$SPLITS_DIR" \
    --cache-dir "$CACHE_DIR" \
    --split "$SPLIT" \
    --top-k "$TOP_K" \
    --max-input-tokens 16384 \
    --max-new-tokens 128 \
    --prompt-format "$FMT" \
    "${EXTRA[@]}" \
    --output "$OUT_JSON"

echo "Done: $(date)"
