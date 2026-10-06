#!/bin/bash
#SBATCH --account=def-yuntian_cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=3:00:00
#SBATCH --job-name=c2l_expA_cpu
#SBATCH --output=%x-%j.out

# Exp A on CPU: incremental vs. full /adapt with no GPU at all, which is the
# configuration the paper claims for a laptop (adapter generation never loads
# the base LLM, so it should be fully CPU-deployable). 8 threads to match the
# paper's laptop configuration.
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
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export C2L_DEVICE=cpu

cd "$HOME/RepoPeftData"
export PYTHONPATH="$HOME/RepoPeftData:$PYTHONPATH"

OUT="$HOME/RepoPeftData/TOOL_EXPS"
mkdir -p "$OUT"

echo "=== Exp A (CPU)  host=$(hostname)  cores=${SLURM_CPUS_PER_TASK:-8} ==="
lscpu | rg -m1 "Model name" || true

python experiments_tool/expA_incremental_vs_full.py \
    --repos-file "$OUT/repos.txt" \
    --repo-timeout "${REPO_TIMEOUT:-420}" \
    --limit "${LIMIT:-16}" \
    --out "$OUT/expA_cpu.json"
echo "=== DONE ==="
