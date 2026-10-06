#!/bin/bash
#SBATCH --job-name=c2l_evo_mt_joint
#SBATCH --output=slurm_logs/c2l_evo_mt_joint_%j.out
#SBATCH --error=slurm_logs/c2l_evo_mt_joint_%j.err
#SBATCH --time=48:00:00
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --account=rrg-yuntian_gpu

# Train a multi-task (assert_rhs + qa) Code2LoRA-GRU **from scratch** on the
# union of the two original training sets -- one stage, no warm-start.
#
# How this differs from the existing multi-task runs, all of which are two-stage
# finetunes on top of the single-task assertion checkpoint:
#   * c2l_evo_multitask      = qa only, no rehearsal            (assert drifts)
#   * c2l_evo_multitask_v2   = full v2 qa, no rehearsal         (assert drifts)
#   * c2l_evo_multitask_v3   = full v2 qa + assert rehearsal
#   * c2l_evo_multitask_joint = single stage, both sets in full  <-- HERE
#
# The combined training set is the plain union of:
#   * assert_rhs : commit_parquet_hf_smartcap/qna/train.parquet  (215,129 rows
#                  at in_repo_split == train) -- the set train_code2lora_gru_v2.sh
#                  used for h100_v2_gru_3ep_h1024_g2048.
#   * qa         : qna_qa_hf_v2/qna/train.parquet                (89,206 rows
#                  at in_repo_split == train) -- the full v2 qa set (diff +
#                  repo-state) that the v2/v3 finetunes used as stage 2.
# 304,335 rows over 45,648 commits; 4,846 commits carry both tasks. The commit
# embeddings are untouched (commit_parquet_hf_v2).
#
# The per-commit QnA cap applies per task, so assert_rhs sees exactly the same
# 215,129 examples per epoch as its single-task run and qa is not crowded out.

set -euo pipefail

source scripts/slurm/common.sh
mkdir -p slurm_logs

export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$SCRATCH/REPO_DATASET/.hf_cache}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/hub}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# Everything is READ from $SCRATCH, but $SCRATCH is over its 1 TB quota, so
# anything this job WRITES (the built qna dir, checkpoints) goes to the project
# allocation instead. Override OUT_ROOT to move both.
OUT_ROOT="${OUT_ROOT:-/project/def-yuntian/lhotsko}"
CKPT_DIR="$OUT_ROOT/TRAINING_CHECKPOINTS"

COMMITS_DIR="${COMMITS_DIR:-$SCRATCH/REPO_DATASET/commit_parquet_hf_v2}"

# ---- Build the combined assert_rhs + qa qna dir (idempotent) ----
ASSERT_TRAIN="${ASSERT_TRAIN:-$SCRATCH/REPO_DATASET/commit_parquet_hf_smartcap/qna/train.parquet}"
ASSERT_EVAL_DIR="${ASSERT_EVAL_DIR:-$SCRATCH/REPO_DATASET/code2lora_snapshots_hf/qna}"
QA_DIR="${QA_DIR:-$SCRATCH/REPO_DATASET/qna_qa_hf_v2/qna}"
QNAS_DIR="${QNAS_DIR:-$OUT_ROOT/REPO_DATASET/qna_multitask_evo_joint}"

# cr_val only: it is the sole suite this run validates on, and the assert
# cr_test shard is another 2.8 GB to copy for nothing. Offline scoring uses the
# regular eval pipeline's own dirs, not this one.
if [ ! -f "$QNAS_DIR/qna/train.parquet" ]; then
    echo "===== Building combined assert_rhs + qa qna dir ====="
    python create_dataset/build_multitask_qna.py \
        --assert-train "$ASSERT_TRAIN" \
        --assert-eval-dir "$ASSERT_EVAL_DIR" \
        --qa-dir "$QA_DIR" \
        --out-dir "$QNAS_DIR" \
        --eval-suites cr_val
else
    echo "===== Reusing existing combined qna dir at $QNAS_DIR ====="
fi

# Both training and eval QnAs come from the combined dir, so the primary eval
# loss covers both tasks.
EVAL_QNAS_DIR="${EVAL_QNAS_DIR:-$QNAS_DIR}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-Coder-1.5B}"

TASKS="${TASKS:-assert_rhs qa}"
TASK_DIM="${TASK_DIM:-64}"

# From-scratch recipe, matching train_code2lora_gru_v2.sh (NOT the gentler
# finetune settings of the v2/v3 two-stage runs).
EPOCHS="${EPOCHS:-3}"
LR="${LR:-5e-5}"
GRU_HIDDEN="${GRU_HIDDEN:-2048}"
HEAD_HIDDEN="${HEAD_HIDDEN:-1024}"
SUFFIX="${SUFFIX:-c2l_evo_multitask_joint}"
OUT_DIR="$CKPT_DIR/CODE2LORA_GRU/${SUFFIX}"
mkdir -p "$OUT_DIR"
BPTT_WINDOW="${BPTT_WINDOW:-16}"
MAX_QNA_PER_COMMIT="${MAX_QNA_PER_COMMIT:-8}"
LM_MICRO_BATCH="${LM_MICRO_BATCH:-1}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-4096}"
PER_STEP_INPUT="${PER_STEP_INPUT:-diff}"
EVAL_EVERY_REPOS="${EVAL_EVERY_REPOS:-80}"
LIMIT_EVAL_REPOS="${LIMIT_EVAL_REPOS:-10}"
LIMIT_TRAIN_REPOS="${LIMIT_TRAIN_REPOS:-0}"
SEED="${SEED:-3407}"

EXTRA_ARGS=()
if [ "$LIMIT_TRAIN_REPOS" != "0" ]; then
    EXTRA_ARGS+=(--limit-train-repos "$LIMIT_TRAIN_REPOS")
fi

echo "===== Train from scratch: Code2LoRA-GRU multi-task (assert_rhs + qa) ====="
echo "Model             : $MODEL_NAME"
echo "Warm-start ckpt   : (none -- single-stage joint training)"
echo "Tasks (idx order) : $TASKS"
echo "Commits dir       : $COMMITS_DIR"
echo "Train QnAs dir    : $QNAS_DIR  (assert_rhs + qa, both in full)"
echo "Eval suite QnAs   : $EVAL_QNAS_DIR"
echo "Output dir        : $OUT_DIR"
echo "Head / GRU hidden : $HEAD_HIDDEN / $GRU_HIDDEN"
echo "Epochs / LR       : $EPOCHS / $LR"
echo "Per-step input    : $PER_STEP_INPUT"
echo "QnA cap per task  : $MAX_QNA_PER_COMMIT"
echo "Seed              : $SEED"
echo "Start             : $(date)"

python hypernetwork/train_code2lora_gru_v2.py \
    --commits-dir "$COMMITS_DIR" \
    --qnas-dir "$QNAS_DIR" \
    --eval-qnas-dir "$EVAL_QNAS_DIR" \
    --output-dir "$OUT_DIR" \
    --model-name "$MODEL_NAME" \
    --tasks $TASKS \
    --task-dim "$TASK_DIM" \
    --rank 16 --alpha 32 \
    --head-hidden-dim "$HEAD_HIDDEN" \
    --gru-hidden-dim "$GRU_HIDDEN" \
    --epochs "$EPOCHS" --lr "$LR" \
    --max-seq-len "$MAX_SEQ_LEN" \
    --per-step-input "$PER_STEP_INPUT" \
    --bptt-window "$BPTT_WINDOW" \
    --lm-micro-batch "$LM_MICRO_BATCH" \
    --max-qna-per-commit "$MAX_QNA_PER_COMMIT" \
    --eval-every-repos "$EVAL_EVERY_REPOS" \
    --eval-suites cr_val \
    --primary-eval-suite cr_val \
    --limit-eval-repos "$LIMIT_EVAL_REPOS" \
    --seed "$SEED" \
    "${EXTRA_ARGS[@]}"

echo "Done: $(date)"
