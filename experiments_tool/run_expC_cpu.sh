#!/bin/bash
#SBATCH --account=def-yuntian_cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --exclusive
#SBATCH --job-name=c2l_expC_cpu
#SBATCH --output=%x-%j.out

# --exclusive: these are latency measurements, and an earlier run that landed
# on a node shared with the Exp D scoring array reported decode throughput that
# could not be reconciled with its own generation times.
#
# Exp C, CPU half: llama.cpp Q4_K_M (the laptop path) plus fp32 transformers on
# the same 8 threads, so the GGUF numbers can be read against a PyTorch CPU
# reference under one protocol. llama.cpp reports load / prompt-eval / eval
# separately, which is what makes the boundaries unambiguous.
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
OUT="$HOME/RepoPeftData/TOOL_EXPS"; mkdir -p "$OUT"
GGUF="$HOME/gguf/qwen2.5-coder-1.5b-Q4_K_M.gguf"

echo "=== Exp C CPU  host=$(hostname)  cores=${SLURM_CPUS_PER_TASK:-8} ==="
lscpu | rg -m1 "Model name" || true
ls -la "$GGUF"

python experiments_tool/expC_runtime_protocol.py \
    --backends gguf,hf --device cpu --threads "${SLURM_CPUS_PER_TASK:-8}" \
    --base-gguf "$GGUF" --llama-cpp "$SCRATCH/llama.cpp" \
    ${LORA_GGUF:+--lora-gguf "$LORA_GGUF"} ${ADAPTER_DIR:+--adapter-dir "$ADAPTER_DIR"} \
    --warm-cache \
    --n-prompts "${N_PROMPTS:-8}" --prompt-tokens "${PROMPT_TOKENS:-355}" \
    --out "$OUT/expC_cpu${TAG:-}.json"
echo "=== DONE ==="
