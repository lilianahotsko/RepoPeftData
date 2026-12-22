#!/bin/bash
#SBATCH --job-name=train_hnet_h1024
#SBATCH --output=slurm_logs/train_hnet_h1024_%j.out
#SBATCH --error=slurm_logs/train_hnet_h1024_%j.err
#SBATCH --time=1-00:00:00
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --account=rrg-yuntian

# Static-track Code2LoRA-Static (Table 1) with hypernetwork hidden dim 1024.
# Identical to scripts/slurm/train_hypernet.sh (HYPERNET/no_oracle, H=512)
# except --hidden-dim; checkpoint selection is the same (best CR-val loss,
# evaluated every 1000 steps -> hypernet_best.pt).
#
#   TRAIN=$(sbatch --parsable scripts/slurm/train_hypernet_h1024.sh)
#   sbatch --dependency=afterok:$TRAIN scripts/slurm/eval_hypernet_h1024.sh

set -euo pipefail
source scripts/slurm/common.sh
mkdir -p slurm_logs

export PYTHONUNBUFFERED=1
OUT="${OUT:-/project/6095632/lhotsko/TRAINING_CHECKPOINTS/HYPERNET/no_oracle_h1024}"
mkdir -p "$OUT"

echo "===== Train: Hypernetwork (static track, hidden 1024) ====="
echo "Output: $OUT"
echo "Start: $(date)"
nvidia-smi -L || true

python hypernetwork/hypernetwork_sampled.py \
    --splits-dir "$SPLITS_DIR" \
    --output-dir "$OUT" \
    --max-seq-len 8192 \
    --hidden-dim 1024 \
    --epochs 3 --grad-accum 8

echo "Done: $(date)"
