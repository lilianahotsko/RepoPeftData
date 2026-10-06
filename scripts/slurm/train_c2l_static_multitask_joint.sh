#!/bin/bash
#SBATCH --job-name=c2l_static_mt_joint
#SBATCH --output=slurm_logs/c2l_static_mt_joint_%j.out
#SBATCH --error=slurm_logs/c2l_static_mt_joint_%j.err
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --account=rrg-yuntian_gpu

# Train a multi-task (assert_rhs + qa) Code2LoRA *static* hypernet in a single
# stage on the union of the two original training sets. There is no prior
# multi-task static checkpoint; this is the static counterpart of
# train_c2l_evo_multitask_joint.sh.
#
# Combined training set:
#   * assert_rhs : code2lora_snapshots_hf/qna/train.parquet  (44,149 anchor QnAs
#                  -- the set train_code2lora_static_v2.sh used).
#   * qa         : qna_qa_hf_v2/qna/train.parquet             (the full v2 qa set).
#
# The static trainer conditions on ONE anchor snapshot per repo and looks QnAs
# up by (repo_id, anchor_sha), so the qa side self-filters to the 6,613 rows
# that land on an anchor commit (369 of the 400 anchors). That filtering is the
# correct behaviour, not a shortcut: a qa prefix is a bare question ("What is
# the main purpose of this commit?"), so it is only answerable at its own
# commit, and the anchor embedding does not describe any other commit.
#
# The QnA cap applies per task, so assert_rhs keeps its full 16/anchor exposure
# while qa gets ~16/anchor instead of being crowded out by the ~110 assertions
# each anchor carries.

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

SRC_SNAPSHOTS_DIR="${SRC_SNAPSHOTS_DIR:-$SCRATCH/REPO_DATASET/code2lora_snapshots_hf}"
QA_DIR="${QA_DIR:-$SCRATCH/REPO_DATASET/qna_qa_hf_v2/qna}"
# The trainer reads commits/ and qna/ from a single --snapshots-dir, so the
# combined dir gets a symlink to the untouched snapshot embeddings.
SNAPSHOTS_DIR="${SNAPSHOTS_DIR:-$OUT_ROOT/REPO_DATASET/qna_multitask_static_joint}"

# cr_val only: it is the sole suite this run validates on, and the assert
# cr_test shard is another 2.8 GB to copy for nothing.
if [ ! -f "$SNAPSHOTS_DIR/qna/train.parquet" ]; then
    echo "===== Building combined assert_rhs + qa qna dir ====="
    python create_dataset/build_multitask_qna.py \
        --assert-train "$SRC_SNAPSHOTS_DIR/qna/train.parquet" \
        --assert-eval-dir "$SRC_SNAPSHOTS_DIR/qna" \
        --qa-dir "$QA_DIR" \
        --out-dir "$SNAPSHOTS_DIR" \
        --eval-suites cr_val
else
    echo "===== Reusing existing combined qna dir at $SNAPSHOTS_DIR ====="
fi

if [ ! -e "$SNAPSHOTS_DIR/commits" ]; then
    echo "Linking commits/ from $SRC_SNAPSHOTS_DIR"
    ln -s "$SRC_SNAPSHOTS_DIR/commits" "$SNAPSHOTS_DIR/commits"
fi

TASKS="${TASKS:-assert_rhs qa}"
TASK_DIM="${TASK_DIM:-64}"

HEAD_HIDDEN="${HEAD_HIDDEN:-1024}"
SUFFIX="${SUFFIX:-c2l_static_multitask_joint}"
OUT_DIR="$CKPT_DIR/CODE2LORA_STATIC/${SUFFIX}"
mkdir -p "$OUT_DIR"

EPOCHS="${EPOCHS:-3}"
LR="${LR:-1e-4}"
LM_MICRO_BATCH="${LM_MICRO_BATCH:-2}"
MAX_QNA_PER_SNAPSHOT="${MAX_QNA_PER_SNAPSHOT:-16}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-4096}"
SEED="${SEED:-3407}"
EVAL_EVERY="${EVAL_EVERY:-500}"
LIMIT_EVAL_SNAPS="${LIMIT_EVAL_SNAPS:-200}"
LIMIT_TRAIN_REPOS="${LIMIT_TRAIN_REPOS:-0}"
LOG_EVERY_ITERS="${LOG_EVERY_ITERS:-50}"
# Unlike train_code2lora_static_v2.sh (SKIP_EVAL=1 by default), validate during
# training: the per-task eval loss is the only in-run signal that both task
# indices are learning, and it drives best-checkpoint selection.
SKIP_EVAL="${SKIP_EVAL:-0}"

EXTRA_ARGS=()
if [ "$LIMIT_TRAIN_REPOS" != "0" ]; then
    EXTRA_ARGS+=(--limit-train-repos "$LIMIT_TRAIN_REPOS")
fi
if [ "$SKIP_EVAL" = "1" ]; then
    EXTRA_ARGS+=(--skip-eval)
fi

echo "===== Train from scratch: Code2LoRA static multi-task (assert_rhs + qa) ====="
echo "Tasks (idx order) : $TASKS"
echo "Snapshots dir     : $SNAPSHOTS_DIR  (commits -> $SRC_SNAPSHOTS_DIR/commits)"
echo "Output dir        : $OUT_DIR"
echo "Head hidden       : $HEAD_HIDDEN"
echo "Epochs / LR       : $EPOCHS / $LR"
echo "QnA cap per task  : $MAX_QNA_PER_SNAPSHOT"
echo "Seed              : $SEED"
echo "Start             : $(date)"

python hypernetwork/train_code2lora_static_v2.py \
    --snapshots-dir "$SNAPSHOTS_DIR" \
    --output-dir "$OUT_DIR" \
    --model-name Qwen/Qwen2.5-Coder-1.5B \
    --tasks $TASKS \
    --task-dim "$TASK_DIM" \
    --rank 16 --alpha 32 --head-hidden-dim "$HEAD_HIDDEN" \
    --epochs "$EPOCHS" --lr "$LR" \
    --max-seq-len "$MAX_SEQ_LEN" \
    --lm-micro-batch "$LM_MICRO_BATCH" \
    --max-qna-per-snapshot "$MAX_QNA_PER_SNAPSHOT" \
    --eval-every-steps "$EVAL_EVERY" \
    --eval-suites cr_val \
    --primary-eval-suite cr_val \
    --limit-eval-snapshots "$LIMIT_EVAL_SNAPS" \
    --log-every-iters "$LOG_EVERY_ITERS" \
    --seed "$SEED" \
    "${EXTRA_ARGS[@]}"

echo "Done: $(date)"
