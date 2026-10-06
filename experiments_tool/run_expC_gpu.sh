#!/bin/bash
#SBATCH --account=rrg-yuntian_gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=1:00:00
#SBATCH --job-name=c2l_expC_gpu
#SBATCH --output=%x-%j.out

# Exp C, GPU half: hf fp16 / 4bit NF4 / 8bit int8 on one H100.
#
# Each backend runs in its OWN python process. In a single process the first
# backend pays CUDA context creation and the cold page-cache read of the
# weights, making later backends look far faster to load -- the exact ordering
# artifact that makes load times incomparable. Separate processes plus
# --warm-cache give every backend the same starting conditions.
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
OUT="$HOME/RepoPeftData/TOOL_EXPS"; mkdir -p "$OUT"

echo "=== Exp C GPU  host=$(hostname)  $(nvidia-smi --query-gpu=name --format=csv,noheader) ==="

for B in ${BACKENDS:-hf 4bit 8bit}; do
  echo "--- backend $B (fresh process) ---"
  python experiments_tool/expC_runtime_protocol.py \
      --backends "$B" --device cuda --threads 8 --warm-cache \
      ${ADAPTER_DIR:+--adapter-dir "$ADAPTER_DIR"} \
      ${MERGE_ADAPTER:+--merge-adapter} \
      --n-prompts "${N_PROMPTS:-8}" --prompt-tokens "${PROMPT_TOKENS:-355}" \
      --out "$OUT/expC_gpu${TAG:-}_$B.json"
done

python - <<'PY'
import json, os
from pathlib import Path
out = Path(os.environ["HOME"]) / "RepoPeftData/TOOL_EXPS"
merged = {"protocol": None, "backends": {}}
for b in ("hf", "4bit", "8bit"):
    p = out / f"expC_gpu{os.environ.get('TAG','')}_{b}.json"
    if not p.exists():
        continue
    d = json.loads(p.read_text())
    merged["protocol"] = d.get("protocol")
    merged["backends"].update(d.get("backends", {}))
(out / f"expC_gpu{os.environ.get('TAG','')}.json").write_text(json.dumps(merged, indent=2))
print(json.dumps(merged, indent=2))
PY
echo "=== DONE ==="
