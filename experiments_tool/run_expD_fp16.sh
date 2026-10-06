#!/bin/bash
#SBATCH --account=rrg-yuntian_gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=3:00:00
#SBATCH --job-name=c2l_expD_fp16
#SBATCH --output=%x-%A_%a.out

# fp16 transformers reference for Exp D, scored on exactly the items the GGUF
# run scored. The published benchmark uses a different item set, so its exact
# match cannot be differenced against the GGUF figure; this can.
set -e

module purge
module load StdEnv/2023 python/3.12 gcc/12.3 cuda/12.6 arrow
source "$SCRATCH/venvs/qwen-cu126-py312/bin/activate"

export HF_HOME="$HOME/.cache/huggingface"
export HUGGINGFACE_HUB_CACHE="$HOME/.cache/huggingface/hub"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export TMPDIR="${SLURM_TMPDIR:-/tmp}"
export PYTHONPATH="$HOME/RepoPeftData:$PYTHONPATH"

cd "$HOME/RepoPeftData"
OUT="$HOME/RepoPeftData/TOOL_EXPS/expD"; mkdir -p "$OUT"
ADAPTERS="/project/def-yuntian/lhotsko/c2l_gguf_adapters"

SPLIT="${SPLIT:-cr_test}"
SHARD="${SLURM_ARRAY_TASK_ID:-0}"
NSHARDS="${NSHARDS:-1}"
echo "=== Exp D fp16  split=$SPLIT shard=$SHARD/$NSHARDS host=$(hostname) ==="

BACKEND="${BACKEND:-fp16}"
python experiments_tool/expD_gguf_accuracy.py \
    --backend "$BACKEND" --device cuda \
    --split "$SPLIT" \
    --adapter-root "$ADAPTERS" \
    --max-new-tokens 64 \
    --limit-repos "${LIMIT_REPOS:-0}" \
    --shard "$SHARD" --num-shards "$NSHARDS" \
    --out "$OUT/expD_${BACKEND}_${SPLIT}_shard${SHARD}of${NSHARDS}.json"
echo "=== DONE ==="
