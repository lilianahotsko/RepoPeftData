#!/bin/bash
# Recompute the EM-vs-repository-size ablation with the calibrated DRC run
# (plain prepend + sentinel ban) in place of the old DRC predictions.
# CPU only: walks every repository to measure non-test source size.
#
# Output: analysis/rebuttal/outputs/repo_size_calibrated/repo_size_ablation.{json,md}

#SBATCH --job-name=repo_size_calib_drc
#SBATCH --output=slurm_logs/repo_size_calib_drc_%j.out
#SBATCH --error=slurm_logs/repo_size_calib_drc_%j.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --account=def-yuntian

set -euo pipefail

source scripts/slurm/common.sh
mkdir -p slurm_logs

export PYTHONUNBUFFERED=1

python analysis/rebuttal/repo_size_ablation.py \
    --drc-dir "$SCRATCH/DRC_V1_FIM_BAN" \
    --drc-stem drc \
    --drc-split-suffix _fim_ban \
    --out-dir analysis/rebuttal/outputs/repo_size_calibrated
