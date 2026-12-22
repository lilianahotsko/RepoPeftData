#!/bin/bash
#SBATCH --job-name=c2l_swap
#SBATCH --output=slurm_logs/c2l_swap_%A_%a.out
#SBATCH --error=slurm_logs/c2l_swap_%A_%a.err
#SBATCH --time=08:00:00
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --account=def-yuntian

# Adapter-swap test + adapter geometry for the reported Code2LoRA-Static
# checkpoint (analysis/rebuttal/adapter_swap_static.py).
#
#   0 cr own (+ geometry over cr_test+ir_test repos)  1 cr swap
#   2 cr mean_emb  3 cr mean_adapter  4 ir swap  5 ir mean_adapter
#
#   sbatch --array=0-5 scripts/slurm/adapter_swap_static.sh
#
#   10-14 cr random donor, seeds 0-4   15-19 ir random donor, seeds 0-4   20 ir own
#   sbatch --array=10-20 scripts/slurm/adapter_swap_static.sh

set -euo pipefail
source scripts/slurm/common.sh
mkdir -p slurm_logs

export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$SCRATCH/REPO_DATASET/.hf_cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

CKPT="${CKPT:-$CKPT_DIR/HYPERNET/no_oracle/hypernet_best.pt}"
OUT_DIR="${OUT_DIR:-/project/6095632/lhotsko/ADAPTER_SWAP_STATIC}"
mkdir -p "$OUT_DIR"

case "${SLURM_ARRAY_TASK_ID:-0}" in
    0) SPLIT=cr_test; COND=own ;;
    1) SPLIT=cr_test; COND=swap ;;
    2) SPLIT=cr_test; COND=mean_emb ;;
    3) SPLIT=cr_test; COND=mean_adapter ;;
    4) SPLIT=ir_test; COND=swap ;;
    5) SPLIT=ir_test; COND=mean_adapter ;;
    1[0-4]) SPLIT=cr_test; COND=random; SEED=$((SLURM_ARRAY_TASK_ID - 10)) ;;
    1[5-9]) SPLIT=ir_test; COND=random; SEED=$((SLURM_ARRAY_TASK_ID - 15)) ;;
    20) SPLIT=ir_test; COND=own ;;
esac
SEED="${SEED:-0}"
TAG="$COND"
[ "$COND" = random ] && TAG="random_s${SEED}"

GEO_ARGS=()
if [ "${SLURM_ARRAY_TASK_ID:-0}" -eq 0 ]; then
    GEO_ARGS=(--geometry-out "$OUT_DIR/geometry_cr_ir.json")
fi

echo "===== Code2LoRA-Static adapter swap  split=$SPLIT cond=$COND  $(date) ====="
python analysis/rebuttal/adapter_swap_static.py \
    --checkpoint "$CKPT" \
    --splits-dir "$SPLITS_DIR" \
    --split "$SPLIT" \
    --condition "$COND" --donor-seed "$SEED" \
    --output "$OUT_DIR/${TAG}_${SPLIT}.json" \
    "${GEO_ARGS[@]}"
echo "Done: $(date)"
