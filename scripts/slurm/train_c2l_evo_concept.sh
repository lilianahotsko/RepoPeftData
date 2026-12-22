#!/bin/bash
#SBATCH --job-name=c2l_evo_concept
#SBATCH --output=slurm_logs/c2l_evo_concept_%j.out
#SBATCH --error=slurm_logs/c2l_evo_concept_%j.err
#SBATCH --time=48:00:00
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --account=rrg-yuntian_gpu

# STAGE B: retrain the multi-task Code2LoRA-GRU from scratch, replacing the
# verbatim-detail `qa` task with the CONCEPTUAL / design-rationale framing
# (neutral, anti-leak) generated over the SAME commits as the original qa set.
#
# Identical recipe to train_c2l_evo_multitask_joint.sh (3 epochs, lr 5e-5,
# h1024/g2048, per-step diff, per-task cap 8, tasks "assert_rhs qa") so the
# resulting checkpoint is directly comparable to c2l_evo_multitask_joint; the
# ONLY change is the qa source -> conceptual QA.
#
#   assert_rhs : commit_parquet_hf_smartcap/qna/train.parquet   (unchanged)
#   qa         : qna_qa_concept_neutral_hf/qna/train.parquet     (CONCEPTUAL)
#
# Prereq: fetch the generation batch first (see Code2LoRADemo/human_eval/stageB
# README / the fetch command in the chat) so QA_DIR/train.parquet exists.

set -euo pipefail

# Self-contained env (does not require pre-exported common.sh vars).
module purge 2>/dev/null || true
module load StdEnv/2023 python/3.12 gcc/12.3 cuda/12.6 arrow
source /scratch/lhotsko/venvs/qwen-cu126-py312/bin/activate
cd /home/lhotsko/RepoPeftData
mkdir -p slurm_logs

export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$SCRATCH/REPO_DATASET/.hf_cache}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/hub}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# Scratch is over quota; everything this job WRITES goes to the project alloc.
OUT_ROOT="${OUT_ROOT:-/project/def-yuntian/lhotsko}"
CKPT_DIR="$OUT_ROOT/TRAINING_CHECKPOINTS"

COMMITS_DIR="${COMMITS_DIR:-$SCRATCH/REPO_DATASET/commit_parquet_hf_v2}"

# ---- Build the combined assert_rhs + CONCEPTUAL-qa qna dir (idempotent) ----
ASSERT_TRAIN="${ASSERT_TRAIN:-$SCRATCH/REPO_DATASET/commit_parquet_hf_smartcap/qna/train.parquet}"
ASSERT_EVAL_DIR="${ASSERT_EVAL_DIR:-$SCRATCH/REPO_DATASET/code2lora_snapshots_hf/qna}"
# Conceptual QA produced by: generate_qna_batch.py --framing concept --neutral
QA_DIR="${QA_DIR:-$OUT_ROOT/REPO_DATASET/qna_qa_concept_neutral_hf/qna}"
QNAS_DIR="${QNAS_DIR:-$OUT_ROOT/REPO_DATASET/qna_multitask_evo_concept}"

if [ ! -f "$QA_DIR/train.parquet" ]; then
    echo "ERROR: $QA_DIR/train.parquet not found. Fetch the generation batch first:" >&2
    echo "  python create_dataset/generate_qna_batch.py poll  --work-dir Code2LoRADemo/human_eval/stageB/concept_batch_work --wait" >&2
    echo "  python create_dataset/generate_qna_batch.py fetch --work-dir Code2LoRADemo/human_eval/stageB/concept_batch_work --out-dir $QA_DIR" >&2
    exit 1
fi

if [ ! -f "$QNAS_DIR/qna/train.parquet" ]; then
    echo "===== Building combined assert_rhs + conceptual-qa qna dir ====="
    python create_dataset/build_multitask_qna.py \
        --assert-train "$ASSERT_TRAIN" \
        --assert-eval-dir "$ASSERT_EVAL_DIR" \
        --qa-dir "$QA_DIR" \
        --out-dir "$QNAS_DIR" \
        --eval-suites cr_val
else
    echo "===== Reusing existing combined qna dir at $QNAS_DIR ====="
fi

EVAL_QNAS_DIR="${EVAL_QNAS_DIR:-$QNAS_DIR}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-Coder-1.5B}"

TASKS="${TASKS:-assert_rhs qa}"
TASK_DIM="${TASK_DIM:-64}"

EPOCHS="${EPOCHS:-3}"
LR="${LR:-5e-5}"
GRU_HIDDEN="${GRU_HIDDEN:-2048}"
HEAD_HIDDEN="${HEAD_HIDDEN:-1024}"
SUFFIX="${SUFFIX:-c2l_evo_concept}"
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

echo "===== STAGE B: Code2LoRA-GRU multi-task (assert_rhs + CONCEPTUAL qa) ====="
echo "Model             : $MODEL_NAME"
echo "Tasks (idx order) : $TASKS"
echo "Commits dir       : $COMMITS_DIR"
echo "QA source (concept): $QA_DIR"
echo "Train QnAs dir    : $QNAS_DIR"
echo "Output dir        : $OUT_DIR"
echo "Head / GRU hidden : $HEAD_HIDDEN / $GRU_HIDDEN"
echo "Epochs / LR       : $EPOCHS / $LR"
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
