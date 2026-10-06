#!/bin/bash
#SBATCH --account=def-yuntian_cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=3:00:00
#SBATCH --job-name=c2l_expB_cpu
#SBATCH --output=%x-%j.out

# Exp B on CPU: the serve-time cost of RAG's extra context tokens on the
# platform c2l-terminal actually targets. 8 threads matches the "laptop CPU"
# configuration used for the latency tables in the paper.
#
# Token counts are device-independent and already measured on GPU, so this run
# does latency only (--n 0).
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

cd "$HOME/RepoPeftData"
export PYTHONPATH="$HOME/RepoPeftData:$PYTHONPATH"

OUT="$HOME/RepoPeftData/TOOL_EXPS"
mkdir -p "$OUT"

echo "=== Exp B (CPU)  host=$(hostname)  cores=${SLURM_CPUS_PER_TASK:-8} ==="
lscpu | rg -m1 "Model name" || true

python experiments_tool/expB_token_overhead.py \
    --split cr_test --device cpu --threads "${SLURM_CPUS_PER_TASK:-8}" \
    --n 0 --latency-n "${LATENCY_N:-20}" \
    --out "$OUT/expB_cpu.json"
echo "=== DONE ==="
