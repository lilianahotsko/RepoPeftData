#!/bin/bash
#SBATCH --job-name=static_eos
#SBATCH --output=slurm_logs/static_eos_%A_%a.out
#SBATCH --error=slurm_logs/static_eos_%A_%a.err
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --account=def-yuntian

# Retrain the static-track fine-tuned baselines with an EOS appended to every
# training target (--append-eos). The original runs never trained a stop
# token (pad == eos was masked out), so they ran on past the answer.
# Hyperparameters are identical to the reported runs:
#   sLoRA   = scripts/slurm/retrain_slora_r16_tuned.sh
#   FFT     = scripts/slurm/train_fft.sh
#   pLoRA   = scripts/slurm/train_prlora_chunk*.sh (run_all_repos.py, 3 epochs)
#
# Array layout (10 tasks):
#   0     -> sLoRA (r16 tuned) + eval cr_test/ir_test
#   1     -> FFT + eval cr_test/ir_test
#   2..9  -> per-repo LoRA, 8 chunks of 52 repos (409 total) + ir_test eval
#
# Submit:
#   sbatch --array=0-9 scripts/slurm/retrain_static_eos.sh

set -euo pipefail
source scripts/slurm/common.sh
mkdir -p slurm_logs

export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$SCRATCH/REPO_DATASET/.hf_cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

OUT_ROOT="${OUT_ROOT:-/project/6095632/lhotsko/STATIC_EOS}"
export HF_DATASETS_CACHE="$OUT_ROOT/.hf_datasets_cache"
RES_DIR="$OUT_ROOT/results"
mkdir -p "$RES_DIR" "$HF_DATASETS_CACHE"

IDX="${SLURM_ARRAY_TASK_ID:-0}"
MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-2048}"
BATCH_SIZE="${BATCH_SIZE:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"
echo "===== static_eos task ${IDX}  start $(date) ====="
nvidia-smi -L || true

if [ "$IDX" -eq 0 ]; then
    OUT_DIR="$OUT_ROOT/SINGLE_LORA_R16_TUNED_EOS"
    python baselines/single_lora/train_single_lora.py \
        --splits-dir "$SPLITS_DIR" \
        --output-dir "$OUT_DIR" \
        --max-seq-length "$MAX_SEQ_LENGTH" \
        --rank 16 --lora-alpha 32 \
        --lora-dropout 0.1 \
        --warmup-ratio 0.10 \
        --epochs 5 --batch-size "$BATCH_SIZE" --grad-accum "$GRAD_ACCUM" --lr 5e-5 \
        --append-eos \
        --no-wandb
    for split in cr_test ir_test; do
        python baselines/single_lora/test_single_lora.py \
            --adapter "$OUT_DIR/adapter" \
            --splits-dir "$SPLITS_DIR" --split "$split" \
            --output "$RES_DIR/single_lora_r16_tuned_eos_${split}.json"
    done

elif [ "$IDX" -eq 1 ]; then
    OUT_DIR="$OUT_ROOT/FFT_EOS"
    python baselines/finetuned/train_finetuned.py \
        --splits-dir "$SPLITS_DIR" \
        --output-dir "$OUT_DIR" \
        --max-seq-length "$MAX_SEQ_LENGTH" \
        --epochs 3 --batch-size "$BATCH_SIZE" --grad-accum "$GRAD_ACCUM" --lr 2e-5 \
        --append-eos \
        --no-wandb
    for split in cr_test ir_test; do
        python baselines/finetuned/test_finetuned.py \
            --model-path "$OUT_DIR/final" \
            --splits-dir "$SPLITS_DIR" --split "$split" \
            --output "$RES_DIR/fft_eos_${split}.json"
    done

else
    CHUNK=$(( IDX - 2 ))
    PER_CHUNK=52
    python baselines/lora_per_repo/run_all_repos.py \
        --splits-dir "$SPLITS_DIR" \
        --output-base "$OUT_ROOT/PER_REPO_LORA_EOS" \
        --repo-offset $(( CHUNK * PER_CHUNK )) \
        --limit-repos "$PER_CHUNK" \
        --eval-split ir_test \
        --epochs 3 \
        --append-eos \
        --no-wandb
fi

echo "Done: $(date)"
