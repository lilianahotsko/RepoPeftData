#!/bin/bash
# Full QA test-set eval: all QnAs in cr_test + ir_test (qna_qa_hf_v2), task=qa only.
# Writes per-shard prediction JSONLs under PRED_DIR for later LLM-judge / ROUGE.
#
# Required env:
#   CKPT      path to gru_head.best.pt
#   SUFFIX    short label (e.g. joint_qa_full)
#
# Optional:
#   NUM_SHARDS (default 4)  -> array width = 2 * NUM_SHARDS (cr_test + ir_test)
#   QNAS_DIR   (default scratch qna_qa_hf_v2)
#
# Submit:
#   CKPT=/project/def-yuntian/lhotsko/TRAINING_CHECKPOINTS/CODE2LORA_GRU/c2l_evo_multitask_joint/gru_head.best.pt \
#   SUFFIX=joint_qa_full \
#   sbatch --array=0-7 evaluation/full_qa_test_eval.sbatch
#SBATCH --job-name=qa_full_ev
#SBATCH --output=slurm_logs/qa_full_ev_%x_%A_%a.out
#SBATCH --error=slurm_logs/qa_full_ev_%x_%A_%a.err
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --account=def-yuntian_gpu
#SBATCH --export=ALL

set -euo pipefail
module purge 2>/dev/null || true
module load StdEnv/2023 python/3.12 gcc/12.3 cuda/12.6 arrow
source /scratch/lhotsko/venvs/qwen-cu126-py312/bin/activate
cd /home/lhotsko/RepoPeftData
mkdir -p slurm_logs

export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$HF_HOME/hub}"

OUT_ROOT=/project/def-yuntian/lhotsko
CKPT="${CKPT:-$OUT_ROOT/TRAINING_CHECKPOINTS/CODE2LORA_GRU/c2l_evo_multitask_joint/gru_head.best.pt}"
SUFFIX="${SUFFIX:-joint_qa_full}"
if [ ! -f "$CKPT" ]; then
  echo "[error] missing checkpoint: $CKPT" >&2
  exit 1
fi

COMMITS_DIR=/scratch/lhotsko/REPO_DATASET/commit_parquet_hf_v2
QNAS_DIR="${QNAS_DIR:-/scratch/lhotsko/REPO_DATASET/qna_qa_hf_v2}"
PRED_DIR="${PRED_DIR:-$OUT_ROOT/EVAL_PREDS/${SUFFIX}}"
EVAL_JSON_DIR="$PRED_DIR/_eval_json"
mkdir -p "$PRED_DIR" "$EVAL_JSON_DIR"

NUM_SHARDS="${NUM_SHARDS:-4}"
SUITES=(cr_test ir_test)
IDX="${SLURM_ARRAY_TASK_ID:-0}"
SUITE_I=$(( IDX / NUM_SHARDS ))
SHARD_I=$(( IDX % NUM_SHARDS ))
if [ "$SUITE_I" -ge "${#SUITES[@]}" ]; then
  echo "[skip] array index $IDX out of range"
  exit 0
fi
SUITE="${SUITES[$SUITE_I]}"

PRED_OUT="${PRED_DIR}/${SUITE}_shard${SHARD_I}of${NUM_SHARDS}.jsonl"
rm -f "$PRED_OUT"

echo "===== full QA eval ====="
echo "CKPT=$CKPT"
echo "SUITE=$SUITE shard=$SHARD_I/$NUM_SHARDS"
echo "QNAS_DIR=$QNAS_DIR"
echo "PRED_OUT=$PRED_OUT"
echo "Start $(date)"
nvidia-smi -L || true

python evaluation/run_code2lora_gru_v2_eval.py \
    --checkpoint "$CKPT" \
    --commits-dir "$COMMITS_DIR" \
    --qnas-dir "$QNAS_DIR" \
    --suite "$SUITE" \
    --tasks qa \
    --output-dir "$EVAL_JSON_DIR" \
    --max-input-tokens 4096 \
    --max-new-tokens 128 \
    --batch-size 8 \
    --qnas-per-commit-limit 0 \
    --bootstrap 0 \
    --shard-i "$SHARD_I" \
    --num-shards "$NUM_SHARDS" \
    --predictions-out "$PRED_OUT" \
    --method-label "code2lora_gru_${SUFFIX}"

echo "Done $(date)"
wc -l "$PRED_OUT" || true
