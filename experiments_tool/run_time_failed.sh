#!/bin/bash
#SBATCH --account=def-yuntian_cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --job-name=c2l_walk_timing
#SBATCH --output=%x-%j.out

# How long does the git+AST walk need for the four cross-repository repos that
# hit the 420s prep timeout? No timeout here, so each repo runs to completion.
set -e

module purge
module load StdEnv/2023 python/3.12 gcc/12.3 arrow
source "$SCRATCH/venvs/qwen-cu126-py312/bin/activate"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=""
export TMPDIR="${SLURM_TMPDIR:-/tmp}"

cd "$HOME/RepoPeftData"
export PYTHONPATH="$HOME/RepoPeftData:$PYTHONPATH"
OUT="$HOME/RepoPeftData/TOOL_EXPS"; mkdir -p "$OUT"

echo "=== walk timing  host=$(hostname) ==="
python experiments_tool/time_failed_repos.py \
    --repos-root "$SCRATCH/REPO_DATASET/repositories" \
    --out "$OUT/expD_walk_timing.json"
echo "=== DONE ==="
