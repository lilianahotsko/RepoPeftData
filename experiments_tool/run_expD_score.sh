#!/bin/bash
#SBATCH --account=def-yuntian_cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --job-name=c2l_expD_score
#SBATCH --output=%x-%j_%a.out

# Exp D phase 2: score held-out assertions through llama.cpp Q4_K_M + the
# repository's GGUF LoRA, on CPU. Sharded by repository via a job array, since
# each llama.cpp invocation reloads the base model (~1.5 s) and there is no
# llama-server binary in this build to keep it resident.
#
# Submit as e.g.: sbatch --array=0-15 run_expD_score.sh
set -e

module purge
module load StdEnv/2023 python/3.12 gcc/12.3 arrow
source "$SCRATCH/venvs/qwen-cu126-py312/bin/activate"

export HF_HOME="$HOME/.cache/huggingface"
export HUGGINGFACE_HUB_CACHE="$HOME/.cache/huggingface/hub"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export TMPDIR="${SLURM_TMPDIR:-/tmp}"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

cd "$HOME/RepoPeftData"
export PYTHONPATH="$HOME/RepoPeftData:$PYTHONPATH"
OUT="$HOME/RepoPeftData/TOOL_EXPS/expD"; mkdir -p "$OUT"
ADAPTERS="/project/def-yuntian/lhotsko/c2l_gguf_adapters"

SPLIT="${SPLIT:-cr_test}"
SHARD="${SLURM_ARRAY_TASK_ID:-0}"
NSHARDS="${NSHARDS:-1}"

echo "=== Exp D score  split=$SPLIT shard=$SHARD/$NSHARDS host=$(hostname) ==="
python experiments_tool/expD_gguf_accuracy.py \
    --split "$SPLIT" \
    --adapter-root "$ADAPTERS" \
    --base-gguf "$HOME/gguf/qwen2.5-coder-1.5b-Q4_K_M.gguf" \
    --llama-cpp "$SCRATCH/llama.cpp" \
    --threads "${SLURM_CPUS_PER_TASK:-8}" \
    --max-per-repo "${MAX_PER_REPO:-0}" \
    --limit-repos "${LIMIT_REPOS:-0}" \
    --shard "$SHARD" --num-shards "$NSHARDS" \
    --out "$OUT/expD_${SPLIT}_shard${SHARD}of${NSHARDS}.json"
echo "=== DONE ==="
