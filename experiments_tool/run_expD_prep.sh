#!/bin/bash
#SBATCH --account=rrg-yuntian_gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=3:00:00
#SBATCH --job-name=c2l_expD_prep
#SBATCH --output=%x-%j.out

# Exp D phase 1: generate each repository's LoRA with the hypernetwork and
# convert it to a GGUF adapter for llama.cpp. GPU because the diff encoder
# dominates; the artefacts are cached so scoring can then run on CPU nodes.
#
# Adapters go to /project (not /scratch, which is over quota, nor /home, which
# has only a few GB free).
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
OUT="$HOME/RepoPeftData/TOOL_EXPS"; mkdir -p "$OUT"
ADAPTERS="/project/def-yuntian/lhotsko/c2l_gguf_adapters"
mkdir -p "$ADAPTERS"

SPLIT="${SPLIT:-cr_test}"
echo "=== Exp D prep  split=$SPLIT  limit=${LIMIT_REPOS:-0}  host=$(hostname) ==="

python experiments_tool/expD_gguf_accuracy.py --prep \
    --split "$SPLIT" \
    --adapter-root "$ADAPTERS" \
    --limit-repos "${LIMIT_REPOS:-0}" \
    --llama-cpp "$SCRATCH/llama.cpp" \
    --out "$OUT/expD_prep_$SPLIT.json"
echo "=== DONE ==="
