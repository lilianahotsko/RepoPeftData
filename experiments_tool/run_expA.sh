#!/bin/bash
#SBATCH --account=rrg-yuntian
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=2:00:00
#SBATCH --job-name=c2l_expA
#SBATCH --output=%x-%j.out

# Exp A only (incremental vs. full /adapt), with a per-repo wall-clock cap and
# resume, so one pathological repository cannot consume the whole allocation.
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

cd "$HOME/RepoPeftData"
export PYTHONPATH="$HOME/RepoPeftData:$PYTHONPATH"

OUT="$HOME/RepoPeftData/TOOL_EXPS"
mkdir -p "$OUT"

echo "=== Exp A  host=$(hostname)  gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader) ==="
echo "=== repo-timeout=${REPO_TIMEOUT:-300}s  resume=${RESUME:-0} ==="
python experiments_tool/expA_incremental_vs_full.py \
    --repos-file "$OUT/repos.txt" \
    --repo-timeout "${REPO_TIMEOUT:-300}" \
    ${RESUME:+--resume} \
    --out "$OUT/expA.json"
echo "=== DONE ==="
