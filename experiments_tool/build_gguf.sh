#!/bin/bash
#SBATCH --account=def-yuntian_cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --job-name=c2l_build_gguf
#SBATCH --output=%x-%j.out

# Build the Q4_K_M base GGUF needed by the CPU (llama.cpp) backend experiments.
#
# Quota-aware: /scratch is over quota and /home has only a few GB free, so the
# intermediate f16 GGUF (~3 GB) is written to node-local $SLURM_TMPDIR and
# deleted implicitly when the job ends; only the ~1 GB Q4_K_M lands in $HOME.
set -e

module purge
module load StdEnv/2023 python/3.12 gcc/12.3 arrow
source "$SCRATCH/venvs/qwen-cu126-py312/bin/activate"

LCPP="$SCRATCH/llama.cpp"
export PYTHONPATH="$LCPP/gguf-py:$PYTHONPATH"
export TMPDIR="${SLURM_TMPDIR:-/tmp}"

SNAP=$(ls -d "$HOME"/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-1.5B/snapshots/*/ | head -1)
OUTDIR="$HOME/gguf"
mkdir -p "$OUTDIR"
F16="$TMPDIR/qwen2.5-coder-1.5b-f16.gguf"
Q4="$OUTDIR/qwen2.5-coder-1.5b-Q4_K_M.gguf"

echo "=== snapshot: $SNAP ==="
echo "=== free space ==="; df -h "$HOME" "$TMPDIR" | tail -3

echo "=== 1/2 convert HF -> f16 GGUF ==="
python "$LCPP/convert_hf_to_gguf.py" "$SNAP" --outfile "$F16" --outtype f16
ls -la "$F16"

echo "=== 2/2 quantize f16 -> Q4_K_M ==="
"$LCPP/build/bin/llama-quantize" "$F16" "$Q4" Q4_K_M 8
ls -la "$Q4"

echo "=== smoke test (raw completion, 8 tokens) ==="
"$LCPP/build/bin/llama-completion" -m "$Q4" \
    -p "def add(a, b):" -n 8 -t 8 --temp 0 2>/dev/null | tail -5 || \
"$LCPP/build/bin/llama-cli" -m "$Q4" -p "def add(a, b):" -n 8 -t 8 --temp 0 2>/dev/null | tail -5

echo "=== DONE ==="
