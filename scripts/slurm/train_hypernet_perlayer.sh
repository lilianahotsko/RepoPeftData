#!/bin/bash
#SBATCH --job-name=train_hnet_pl
#SBATCH --output=slurm_logs/train_hnet_perlayer_%j.out
#SBATCH --error=slurm_logs/train_hnet_perlayer_%j.err
#SBATCH --time=1-12:00:00
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --account=def-yuntian

# Code2LoRA-Static with per-layer adapters (--per-layer): a learned layer
# embedding is added to the trunk output and the shared heads run once per
# layer, so each of the 28 layers gets its own A/B instead of one A/B per
# module type reused in every layer. All other settings match the reported
# run (scripts/slurm/train_hypernet.sh -> HYPERNET/no_oracle).
#
#   sbatch scripts/slurm/train_hypernet_perlayer.sh

set -euo pipefail
source scripts/slurm/common.sh
mkdir -p slurm_logs

export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$SCRATCH/REPO_DATASET/.hf_cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE="${WANDB_MODE:-offline}"

OUT_DIR="${OUT_DIR:-/project/6095632/lhotsko/HYPERNET_PERLAYER/no_oracle}"
mkdir -p "$OUT_DIR"

echo "===== Train: Code2LoRA-Static per-layer  $(date) ====="
python hypernetwork/hypernetwork_sampled.py \
    --splits-dir "$SPLITS_DIR" \
    --output-dir "$OUT_DIR" \
    --max-seq-len 8192 \
    --epochs 3 --grad-accum 8 \
    --per-layer
echo "Done: $(date)"
