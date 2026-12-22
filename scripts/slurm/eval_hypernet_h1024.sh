#!/bin/bash
#SBATCH --job-name=eval_hnet_h1024
#SBATCH --output=slurm_logs/eval_hnet_h1024_%j.out
#SBATCH --error=slurm_logs/eval_hnet_h1024_%j.err
#SBATCH --time=10:00:00
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --account=rrg-yuntian

# CR/IR test evaluation of the hidden-1024 static-track hypernetwork, same
# evaluator as the Table 1 row (scripts/slurm/reeval_hypernets.sh). Results go
# to ${CKPT}_results/{cr_test,ir_test}/results.json.

set -euo pipefail
source scripts/slurm/common.sh
mkdir -p slurm_logs

export PYTHONUNBUFFERED=1
CKPT="${CKPT:-/project/6095632/lhotsko/TRAINING_CHECKPOINTS/HYPERNET/no_oracle_h1024}"

echo "===== Eval: Hypernetwork (static track, hidden 1024) ====="
echo "Checkpoint: $CKPT"
echo "Start: $(date)"

python hypernetwork/hypernetwork_sampled_test.py \
    --checkpoint "$CKPT" \
    --splits-dir "$SPLITS_DIR" \
    --splits cr_test ir_test

echo "Done: $(date)"
