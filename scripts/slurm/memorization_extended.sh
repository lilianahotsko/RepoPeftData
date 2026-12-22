#!/bin/bash
#SBATCH --job-name=mem_extended
#SBATCH --output=slurm_logs/mem_extended_%j.out
#SBATCH --error=slurm_logs/mem_extended_%j.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --account=def-yuntian

# CPU-only: template-memorization probe and nearest-training-repository
# similarity analysis (analysis/rebuttal/memorization_extended.py).

set -euo pipefail
source scripts/slurm/common.sh
mkdir -p slurm_logs
python analysis/rebuttal/memorization_extended.py "$@"
