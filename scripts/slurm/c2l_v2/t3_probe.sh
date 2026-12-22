#!/bin/bash
#SBATCH --job-name=c2l2_t3probe
#SBATCH --output=slurm_logs/c2l2_t3probe_%A_%a.out
#SBATCH --error=slurm_logs/c2l2_t3probe_%A_%a.err
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --account=def-yuntian

# T3: install each candidate repo offline and record passing tests + per-test coverage.
#   sbatch --array=0-151 scripts/slurm/c2l_v2/t3_probe.sh

set -euo pipefail
source scripts/slurm/common.sh
mkdir -p slurm_logs
export PYTHONUNBUFFERED=1
T3=/project/6095632/lhotsko/C2L_V2/t3
python evaluation/t3_exec/probe_repo.py --repo-ids-file "${REPO_LIST:-$T3/candidates.txt}" \
    --index "${SLURM_ARRAY_TASK_ID:-0}"
