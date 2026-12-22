#!/bin/bash
#SBATCH --job-name=sig_followups
#SBATCH --output=slurm_logs/sig_followups_%j.out
#SBATCH --error=slurm_logs/sig_followups_%j.err
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --account=def-yuntian

# CPU-only: paired significance for the follow-up runs
# (analysis/rebuttal/significance_followups.py). Safe to re-run; inputs that
# do not exist yet are listed as missing.

set -euo pipefail
source scripts/slurm/common.sh
mkdir -p slurm_logs
python analysis/rebuttal/significance_followups.py "$@"
