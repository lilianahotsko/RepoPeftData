#!/bin/bash
#SBATCH --job-name=h1024_collect
#SBATCH --output=slurm_logs/h1024_collect_%j.out
#SBATCH --error=slurm_logs/h1024_collect_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --account=def-yuntian

# Collects the hidden-1024 GPU runs (h1024_scaling.sh, h1024_drc8k.sh) into
# the scaling table / figure and the Code2LoRA-Static + DRC row, next to the
# current H=512 values. Run after h1024_static_analyses.sh (uses its h1024 tree).
# Output: /project/6095632/lhotsko/H1024_STATIC/collect.md, h1024/figs/scaling_law.pdf

set -uo pipefail

W=/project/6095632/lhotsko/H1024_STATIC
P=/project/6095632/lhotsko/TRAINING_CHECKPOINTS/HYPERNET
SCR=/scratch/lhotsko
V=$W/h1024

module load StdEnv/2023 python/3.12 arrow
source $SCR/venvs/qwen-cu126-py312/bin/activate

# Same points as the paper figure (no 300-repo point at H=512).
for N in 10 25 50 100 150 200 500 623; do
    f=$P/scale_${N}repos_h1024_results/cr_test/results.json
    rm -f "$V/BASELINES/hypernet_scale_${N}_cr_test.json"
    [[ -f $f ]] && ln -s "$f" "$V/BASELINES/hypernet_scale_${N}_cr_test.json"
done
f=$P/drc8k_h1024_results
for s in cr_test ir_test; do
    [[ -f $f/$s/results.json ]] && ln -sfn "$f/$s/results.json" "$V/BASELINES/hypernet_drc8k_${s}.json"
done

cd "$V/code"
SCRATCH=$V/scratch_view python analysis/scaling_law.py --output "$V/figs/scaling_law.pdf" \
    > "$W/scaling_law_h1024.log" 2>&1 || echo "scaling_law.py failed (see log)"

python - <<'EOF' > "$W/collect.md"
import json
from pathlib import Path
P = Path("/project/6095632/lhotsko/TRAINING_CHECKPOINTS/HYPERNET")
S = Path("/scratch/lhotsko/BASELINES")
old = {10: 57.7, 25: 60.9, 50: 60.9, 100: 61.3, 150: 61.5, 200: 62.2, 409: 63.8, 500: 61.2, 623: 63.5}

def em(f):
    try:
        return json.load(open(f))["exact_match_pct"]
    except Exception:
        return None

print("## Scaling table (table-ablation_data), CR test EM\n")
print("| Training repos | H=512 (paper) | H=1024 |")
print("|---|---|---|")
for n in (10, 25, 50, 100, 150, 200, 300, 409, 500, 623):
    f = (P / "no_oracle_h1024_results/cr_test/results.json" if n == 409
         else P / f"scale_{n}repos_h1024_results/cr_test/results.json")
    e = em(f)
    print(f"| {n} | {old.get(n, '—')} | {f'{e:.2f}' if e is not None else 'not finished'} |")

print("\n## Code2LoRA-Static + DRC row (table-drc_comparison)\n")
print("| Split | H=512 (paper) EM / EditSim / CodeBLEU | H=1024 EM / EditSim / CodeBLEU |")
print("|---|---|---|")
for s in ("cr_test", "ir_test"):
    cells = []
    for f in (S / f"hypernet_drc8k_{s}.json", P / f"drc8k_h1024_results/{s}/results.json"):
        try:
            d = json.load(open(f))
            cells.append(f"{d['exact_match_pct']:.2f} / {d['edit_similarity']:.3f} / {d['code_bleu']:.3f}")
        except Exception:
            cells.append("not finished")
    print(f"| {s} | {cells[0]} | {cells[1]} |")
EOF
cat "$W/collect.md"
echo; tail -25 "$W/scaling_law_h1024.log"
