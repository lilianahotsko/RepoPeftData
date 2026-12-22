#!/bin/bash
#SBATCH --job-name=c2l2_finalize
#SBATCH --output=slurm_logs/c2l2_finalize_%j.out
#SBATCH --error=slurm_logs/c2l2_finalize_%j.err
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --account=def-yuntian

# TASK=t1|t2 sbatch --dependency=afterok:<array> scripts/slurm/c2l_v2/finalize_tasks.sh

set -euo pipefail
source scripts/slurm/common.sh
V2_ROOT="${V2_ROOT:-/project/6095632/lhotsko/C2L_V2}"
TASK="${TASK:-t1}"
python create_dataset/finalize_crossfile_tasks.py --task "$TASK" \
    --shards-dir "$V2_ROOT/tasks/$TASK/shards" --out-dir "$V2_ROOT/tasks/$TASK"
