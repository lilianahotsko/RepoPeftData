#!/bin/bash
#SBATCH --job-name=c2l2_tasks
#SBATCH --output=slurm_logs/c2l2_tasks_%A_%a.out
#SBATCH --error=slurm_logs/c2l2_tasks_%A_%a.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --account=def-yuntian

# T1 (MODE=static) / T2 (MODE=evo) cross-file completion shards.
#   sbatch --array=0-15 --export=ALL,MODE=static scripts/slurm/c2l_v2/build_crossfile_tasks.sh
#   sbatch --array=0-15 --export=ALL,MODE=evo    scripts/slurm/c2l_v2/build_crossfile_tasks.sh
# then finalize_crossfile_tasks.py (see c2l_v2/finalize_tasks.sh).

set -euo pipefail
source scripts/slurm/common.sh
mkdir -p slurm_logs
export PYTHONUNBUFFERED=1

V2_ROOT="${V2_ROOT:-/project/6095632/lhotsko/C2L_V2}"
MODE="${MODE:-static}"
NUM_SHARDS="${NUM_SHARDS:-16}"
TASK=$([ "$MODE" = static ] && echo t1 || echo t2)
TL="$SCRATCH/REPO_DATASET/commit_parquet_hf_v2/commits"

python create_dataset/build_crossfile_tasks.py --mode "$MODE" \
    --digests-dir "$V2_ROOT/digests" \
    --out-dir "$V2_ROOT/tasks/$TASK/shards" \
    --shard-i "${SLURM_ARRAY_TASK_ID:-0}" --num-shards "$NUM_SHARDS" \
    --workers "${SLURM_CPUS_PER_TASK:-8}" \
    --timeline-parquets "$TL/train.parquet" "$TL/cr_val.parquet" "$TL/cr_test.parquet" "$TL/ood_test.parquet"
