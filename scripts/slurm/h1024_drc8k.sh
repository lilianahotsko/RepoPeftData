#!/bin/bash
#SBATCH --job-name=h1024_drc8k
#SBATCH --output=slurm_logs/h1024_drc8k_%j.out
#SBATCH --error=slurm_logs/h1024_drc8k_%j.err
#SBATCH --time=2-00:00:00
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --account=rrg-yuntian

# Code2LoRA-Static + DRC row of tables/table-drc_comparison.tex, retrained with
# hypernetwork hidden dim 1024. Identical to train_hypernet_drc8k.sh +
# eval_hnet_drc8k.sh except --hidden-dim 1024 and the output location.

set -euo pipefail
source scripts/slurm/common.sh
mkdir -p slurm_logs

export PYTHONUNBUFFERED=1
export WANDB_DIR=/project/6095632/lhotsko/H1024_STATIC/wandb
mkdir -p "$WANDB_DIR"

OUT="/project/6095632/lhotsko/TRAINING_CHECKPOINTS/HYPERNET/drc8k_h1024"
mkdir -p "$OUT"

echo "===== Train: Code2LoRA-Static + DRC (hidden 1024) ====="
echo "Output: $OUT"
echo "Start: $(date)"
nvidia-smi -L || true

if [[ ! -f "$OUT/hypernet_best.pt" ]]; then
    python hypernetwork/hypernetwork_sampled.py \
        --splits-dir "$SPLITS_DIR" \
        --output-dir "$OUT" \
        --use-oracle \
        --oracle-cache-dir "$SCRATCH/ORACLE_CONTEXT_CACHE_V2" \
        --max-seq-len 8192 \
        --hidden-dim 1024 \
        --epochs 3 --grad-accum 8
fi

echo "--- Eval on CR / IR test ---"
python hypernetwork/hypernetwork_sampled_test.py \
    --checkpoint "$OUT" \
    --splits-dir "$SPLITS_DIR" \
    --splits cr_test ir_test

echo "Results: ${OUT}_results/{cr_test,ir_test}/results.json"
echo "Done: $(date)"
