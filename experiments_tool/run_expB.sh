#!/bin/bash
#SBATCH --account=rrg-yuntian
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=1:30:00
#SBATCH --job-name=c2l_expB
#SBATCH --output=%x-%j.out

# Exp B only (serve-time token overhead): run standalone so it does not queue
# behind Exp A, whose per-repo cost is dominated by the git+AST walk and can be
# very slow on repositories with large generated test files.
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

echo "=== Exp B  host=$(hostname)  gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader) ==="
python experiments_tool/expB_token_overhead.py \
    --split cr_test --n 3000 --latency-n 100 --out "$OUT/expB.json"
echo "=== DONE ==="
