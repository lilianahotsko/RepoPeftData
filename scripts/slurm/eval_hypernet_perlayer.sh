#!/bin/bash
#SBATCH --job-name=eval_hnet_pl
#SBATCH --output=slurm_logs/eval_hnet_perlayer_%A_%a.out
#SBATCH --error=slurm_logs/eval_hnet_perlayer_%A_%a.err
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --account=def-yuntian

# Evaluate the per-layer Code2LoRA-Static checkpoint (best eval loss, same
# selection rule as the reported run) with the reported decoding.
#   0 cr_test / 1 ir_test   -> ${CKPT_DIR}_results/<split>/results.json
#
#   sbatch --array=0-1 --dependency=afterok:<train> scripts/slurm/eval_hypernet_perlayer.sh

set -euo pipefail
source scripts/slurm/common.sh
mkdir -p slurm_logs

export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$SCRATCH/REPO_DATASET/.hf_cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

CKPT="${CKPT:-/project/6095632/lhotsko/HYPERNET_PERLAYER/no_oracle}"
case "${SLURM_ARRAY_TASK_ID:-0}" in
    0) SPLIT=cr_test ;;
    1) SPLIT=ir_test ;;
esac

python hypernetwork/hypernetwork_sampled_test.py \
    --checkpoint "$CKPT" \
    --splits-dir "$SPLITS_DIR" \
    --split "$SPLIT"
echo "Done: $(date)"
