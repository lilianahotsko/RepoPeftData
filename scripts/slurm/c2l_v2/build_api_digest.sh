#!/bin/bash
#SBATCH --job-name=c2l2_digest
#SBATCH --output=slurm_logs/c2l2_digest_%A_%a.out
#SBATCH --error=slurm_logs/c2l2_digest_%A_%a.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --account=def-yuntian

# Per-blob API digests + symbol tables at HEAD and every evolution-timeline commit.
#   sbatch --array=0-15 scripts/slurm/c2l_v2/build_api_digest.sh

set -euo pipefail
source scripts/slurm/common.sh
mkdir -p slurm_logs
export PYTHONUNBUFFERED=1

V2_ROOT="${V2_ROOT:-/project/6095632/lhotsko/C2L_V2}"
NUM_SHARDS="${NUM_SHARDS:-16}"
TL="$SCRATCH/REPO_DATASET/commit_parquet_hf_v2/commits"

python create_dataset/build_api_digest.py \
    --out-dir "$V2_ROOT/digests" \
    --shard-i "${SLURM_ARRAY_TASK_ID:-0}" --num-shards "$NUM_SHARDS" \
    --workers "${SLURM_CPUS_PER_TASK:-8}" \
    ${DIGEST_EXTRA:-} \
    --timeline-parquets "$TL/train.parquet" "$TL/cr_val.parquet" "$TL/cr_test.parquet" "$TL/ood_test.parquet"
