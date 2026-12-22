#!/bin/bash
#SBATCH --job-name=h1024_scale
#SBATCH --output=slurm_logs/h1024_scale_%A_%a.out
#SBATCH --error=slurm_logs/h1024_scale_%A_%a.err
#SBATCH --time=1-12:00:00
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --account=rrg-yuntian
#SBATCH --array=0-8

# Scaling-law series (Table "ablation_data", figs/scaling_law.pdf) retrained
# with hypernetwork hidden dim 1024. Identical to scripts/slurm/scale_hypernet_*.sh
# except --hidden-dim 1024 and the output location. The 409-repo point is the
# existing HYPERNET/no_oracle_h1024 run, so it is not retrained here.
#
#   task:  0   1   2   3    4    5    6    7    8
#   N:     10  25  50  100  150  200  300  500  623
# 500 and 623 use the expanded splits, as in scale_hypernet_{500,623}.sh.

set -euo pipefail
source scripts/slurm/common.sh
mkdir -p slurm_logs

export PYTHONUNBUFFERED=1
export WANDB_DIR=/project/6095632/lhotsko/H1024_STATIC/wandb
mkdir -p "$WANDB_DIR"

NS=(10 25 50 100 150 200 300 500 623)
N=${NS[$SLURM_ARRAY_TASK_ID]}
OUT="/project/6095632/lhotsko/TRAINING_CHECKPOINTS/HYPERNET/scale_${N}repos_h1024"
mkdir -p "$OUT"

if [[ $N -ge 500 ]]; then
    SPLITS="$SCRATCH/REPO_DATASET/expanded"
else
    SPLITS="$SPLITS_DIR"
fi
LIMIT=()
if [[ $N -ne 623 ]]; then
    LIMIT=(--limit-train-repos "$N")
fi

echo "===== Scaling (hidden 1024): N=$N repos ====="
echo "Splits: $SPLITS"
echo "Output: $OUT"
echo "Start: $(date)"
nvidia-smi -L || true

if [[ ! -f "$OUT/hypernet_best.pt" ]]; then
    python hypernetwork/hypernetwork_sampled.py \
        --splits-dir "$SPLITS" \
        --output-dir "$OUT" \
        "${LIMIT[@]}" \
        --max-seq-len 8192 \
        --hidden-dim 1024 \
        --epochs 3 --grad-accum 8
fi

echo "--- Eval on CR test ---"
python hypernetwork/hypernetwork_sampled_test.py \
    --checkpoint "$OUT" \
    --splits-dir "$SPLITS" \
    --split cr_test

echo "Results: ${OUT}_results/cr_test/results.json"
echo "Done: $(date)"
