#!/bin/bash
#SBATCH --job-name=t2l-static-fair
#SBATCH --account=def-yuntian
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=slurm_logs/t2l_static_fair_%A_%a.out
#SBATCH --error=slurm_logs/t2l_static_fair_%A_%a.err

# Static-track (cr_test / ir_test) evaluation of a Text2LoRA Code-SFT
# hypermod in its training format (prefix + "\n### Target:\n") with the
# FIM-token ban used by the other static baselines.
#
#   0 cr_test / 1 ir_test
#
#   HYPERMOD_DIR=<run dir> OUT_DIR=<dir> sbatch --array=0-1 \
#       scripts/slurm/eval_text2lora_static_fair.sh

set -euo pipefail
source scripts/slurm/common.sh
mkdir -p slurm_logs

export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$SCRATCH/REPO_DATASET/.hf_cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

T2L_DIR="${T2L_DIR:-$(pwd)/baselines/text2lora_moved}"
export PYTHONPATH="$T2L_DIR/src:${PYTHONPATH:-}"
HYPERMOD_DIR="${HYPERMOD_DIR:?set HYPERMOD_DIR}"
# v2 embeddings (what Code-SFT v2 was trained on); the 12 static repos the
# v2 extraction missed fall back to their v1 embedding.
CODE_EMB="${CODE_EMB:-/project/6095632/lhotsko/T2L_FAIR/code_embeddings_v2_with_ood_v1fallback.pt}"
OUT_DIR="${OUT_DIR:?set OUT_DIR}"
mkdir -p "$OUT_DIR"

case "${SLURM_ARRAY_TASK_ID:-0}" in
    0) SPLIT=cr_test ;;
    1) SPLIT=ir_test ;;
esac

echo "===== Text2LoRA static fair eval  split=$SPLIT  $(date) ====="
echo "Hypermod : $HYPERMOD_DIR"
echo "Code emb : $CODE_EMB"

python baselines/text2lora/evaluate_text2lora_code.py \
    --hypermod-dir "$HYPERMOD_DIR" \
    --code-emb-path "$CODE_EMB" \
    --text2lora-dir "$T2L_DIR" \
    --split "$SPLIT" \
    --splits-dir "$SPLITS_DIR" \
    --target-marker \
    --fim-ban \
    --output "$OUT_DIR/${SPLIT}.json"

echo "Done: $(date)"
