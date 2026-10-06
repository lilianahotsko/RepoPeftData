#!/bin/bash
#SBATCH --account=rrg-yuntian_gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=3:00:00
#SBATCH --job-name=c2l_expD_prep
#SBATCH --output=%x-%A_%a.out

# Sharded version of run_expD_prep.sh. ir_test has 409 repositories, which a
# single task cannot finish inside the 3 h wall clock, so each array task owns
# a disjoint slice of the repository list. Adapters already built by an earlier
# run are detected in the shared adapter root and skipped.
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
export C2L_LLAMACPP="$SCRATCH/llama.cpp"
export PYTHONPATH="$HOME/RepoPeftData:$SCRATCH/llama.cpp/gguf-py:$PYTHONPATH"

cd "$HOME/RepoPeftData"
OUT="$HOME/RepoPeftData/TOOL_EXPS/expD"; mkdir -p "$OUT"
ADAPTERS="/project/def-yuntian/lhotsko/c2l_gguf_adapters"
mkdir -p "$ADAPTERS"

SPLIT="${SPLIT:-ir_test}"
SHARD="${SLURM_ARRAY_TASK_ID:-0}"
NSHARDS="${NSHARDS:-8}"
echo "=== Exp D prep  split=$SPLIT  shard=$SHARD/$NSHARDS  host=$(hostname) ==="

python experiments_tool/expD_gguf_accuracy.py --prep \
    --split "$SPLIT" \
    --adapter-root "$ADAPTERS" \
    --shard "$SHARD" --num-shards "$NSHARDS" \
    --llama-cpp "$SCRATCH/llama.cpp" \
    --out "$OUT/expD_prep_${SPLIT}_shard${SHARD}of${NSHARDS}.json"
echo "=== DONE ==="
