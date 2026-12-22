#!/bin/bash
#SBATCH --job-name=train_hnet_v2
#SBATCH --output=slurm_logs/train_hnet_v2_%j.out
#SBATCH --error=slurm_logs/train_hnet_v2_%j.err
#SBATCH --time=1-12:00:00
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --account=def-yuntian

# Code2LoRA-Static v2: per-layer generated adapters (rank 16) + a learned
# per-layer base LoRA (rank 16) + z-scored repo embeddings. Optimisation and
# checkpoint selection match the reported run (train_hypernet.sh).
#
#   VARIANT=pt        pretrained Qwen2.5-Coder-1.5B backbone
#   VARIANT=pt_const  same, conditioning removed (constant input; control)
#   VARIANT=fft       EOS-fixed FFT backbone, FFT prompt format
#   VARIANT=fft_const same, conditioning removed (control)
#
#   VARIANT=fft sbatch --export=ALL scripts/slurm/train_hypernet_v2.sh

set -euo pipefail
source scripts/slurm/common.sh
mkdir -p slurm_logs

export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$SCRATCH/REPO_DATASET/.hf_cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE="${WANDB_MODE:-offline}"

VARIANT="${VARIANT:?set VARIANT=pt|pt_const|fft|fft_const}"
FFT_EOS="${FFT_EOS:-/project/6095632/lhotsko/STATIC_EOS/FFT_EOS/final}"
OUT_ROOT="${OUT_ROOT:-/project/6095632/lhotsko/HYPERNET_V2}"

ARGS=(--per-layer --base-rank 16 --ctx-standardize --rank 16 --alpha 64)
case "$VARIANT" in
    pt)        ;;
    pt_const)  ARGS+=(--constant-ctx) ;;
    fft)       ARGS+=(--model-name "$FFT_EOS" --target-marker '\n### Target:\n') ;;
    fft_const) ARGS+=(--model-name "$FFT_EOS" --target-marker '\n### Target:\n' --constant-ctx) ;;
    *) echo "unknown VARIANT=$VARIANT"; exit 1 ;;
esac

OUT_DIR="${OUT_DIR:-$OUT_ROOT/$VARIANT}"
mkdir -p "$OUT_DIR"
read -r -a EXTRA <<< "${EXTRA_ARGS:-}"
ARGS+=("${EXTRA[@]}")

echo "===== Train: Code2LoRA-Static v2  variant=$VARIANT  $(date) ====="
python hypernetwork/hypernetwork_sampled.py \
    --splits-dir "$SPLITS_DIR" \
    --output-dir "$OUT_DIR" \
    --max-seq-len 8192 \
    --epochs 3 --grad-accum 8 \
    "${ARGS[@]}"
echo "Done: $(date)"
