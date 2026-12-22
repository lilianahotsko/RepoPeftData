#!/bin/bash
#SBATCH --job-name=c2l2_fft_evo
#SBATCH --output=/project/6095632/lhotsko/FFT_EVO/logs/%x_%j.out
#SBATCH --error=/project/6095632/lhotsko/FFT_EVO/logs/%x_%j.err
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --account=rrg-yuntian

# FFT on exactly the Code2LoRA-Evo training set (in_repo_split == train of the
# smart-cap QnA parquet: 215,129 QnAs / 45,516 commits, <= 8 per commit), with
# the Table 2 static FFT recipe (lr 2e-5, 3 epochs, effective batch 32,
# warmup 0.05, cosine, no weight decay, EOS) at Code2LoRA-Evo's 4096 tokens.
# One epoch per job (~7.5 h); submit EPOCHS jobs chained with afterany, each
# resumes from the previous epoch's checkpoint + optimizer state.

set -euo pipefail
cd /home/lhotsko/RepoPeftData
source scripts/slurm/common.sh

export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$SCRATCH/REPO_DATASET/.hf_cache}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$HF_HOME/hub}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

QNA_PARQUET="${QNA_PARQUET:-$SCRATCH/REPO_DATASET/commit_parquet_hf_smartcap/qna/train.parquet}"
EPOCHS="${EPOCHS:-3}"
LR="${LR:-2e-5}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-4096}"
BATCH_SIZE="${BATCH_SIZE:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-32}"
OUT_DIR="${OUT_DIR:-/project/6095632/lhotsko/FFT_EVO/ep${EPOCHS}_lr${LR}_${MAX_SEQ_LEN}}"
mkdir -p "$OUT_DIR"

echo "===== FFT on Code2LoRA-Evo train set ====="
echo "Output : $OUT_DIR"
echo "Epochs / LR / len / eff. batch : $EPOCHS / $LR / $MAX_SEQ_LEN / $((BATCH_SIZE * GRAD_ACCUM))"
echo "Start  : $(date)"

python baselines/finetuned/train_fft_v2.py \
    --qna-parquet "$QNA_PARQUET" \
    --output-dir "$OUT_DIR" \
    --model-name Qwen/Qwen2.5-Coder-1.5B \
    --in-repo-split train --max-qna-per-commit 8 \
    --epochs "$EPOCHS" --lr "$LR" \
    --weight-decay 0.0 --warmup-ratio 0.05 \
    --max-seq-len "$MAX_SEQ_LEN" \
    --batch-size "$BATCH_SIZE" --grad-accum "$GRAD_ACCUM" \
    --save-every-steps 0 \
    --resume --epochs-per-job "${EPOCHS_PER_JOB:-1}" \
    --seed 3407

echo "Done: $(date)"
