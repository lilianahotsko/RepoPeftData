#!/bin/bash
#SBATCH --account=rrg-yuntian
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=2:00:00
#SBATCH --job-name=c2l_tool_exps
#SBATCH --output=%x-%j.out

# MODE=sanity|full  (default full). Set via: sbatch --export=ALL,MODE=sanity run_tool_exps.sh
set -e
MODE="${MODE:-full}"

module purge
module load StdEnv/2023 python/3.12 gcc/12.3 cuda/12.6 arrow
source "$SCRATCH/venvs/qwen-cu126-py312/bin/activate"

export HF_HOME="$HOME/.cache/huggingface"
export HUGGINGFACE_HUB_CACHE="$HOME/.cache/huggingface/hub"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
# /scratch is over quota -> write everything to node-local + $HOME
export TMPDIR="${SLURM_TMPDIR:-/tmp}"

cd "$HOME/RepoPeftData"
export PYTHONPATH="$HOME/RepoPeftData:$PYTHONPATH"

OUT="$HOME/RepoPeftData/TOOL_EXPS"
mkdir -p "$OUT"
REPOS_FILE="$OUT/repos.txt"

echo "=== MODE=$MODE  host=$(hostname)  gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader) ==="
python -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available())"

if [ "$MODE" = "sanity" ]; then
  echo "### Exp A (sanity: 2 repos)"
  python experiments_tool/expA_incremental_vs_full.py \
      --repos-file "$REPOS_FILE" --limit 2 --out "$OUT/expA_sanity.json"
  echo "### Exp B (sanity: n=100, latency-n=20)"
  python experiments_tool/expB_token_overhead.py \
      --split cr_test --n 100 --latency-n 20 --out "$OUT/expB_sanity.json"
else
  echo "### Exp A (full)"
  python experiments_tool/expA_incremental_vs_full.py \
      --repos-file "$REPOS_FILE" --repo-timeout "${REPO_TIMEOUT:-300}" \
      ${RESUME:+--resume} --out "$OUT/expA.json"
  echo "### Exp B (full)"
  python experiments_tool/expB_token_overhead.py \
      --split cr_test --n 3000 --latency-n 100 --out "$OUT/expB.json"
fi
echo "=== DONE ==="
