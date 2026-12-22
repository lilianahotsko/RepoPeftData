#!/bin/bash
#SBATCH --job-name=h1024_analyses
#SBATCH --output=slurm_logs/h1024_analyses_%A_%a.out
#SBATCH --error=slurm_logs/h1024_analyses_%A_%a.err
#SBATCH --time=10:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --account=def-yuntian
#SBATCH --array=0-1

# Re-runs every static-track analysis that consumes Code2LoRA-Static's
# predictions, once per hypernetwork width, without touching the repository's
# own outputs:
#   task 0 = h512  (current Table 1 checkpoint; reproduces the paper numbers)
#   task 1 = h1024 (HYPERNET/no_oracle_h1024)
#
# Each variant gets its own copy of the analysis code under
# $W/<variant>/code, a shadow BASELINES directory in which only
# hypernet_no_oracle_{cr,ir}_test.json differ, and a shadow $SCRATCH root that
# links everything else to the real /scratch/lhotsko.
# Outputs: $W/<variant>/out, $W/<variant>/figs.

set -euo pipefail

W=/project/6095632/lhotsko/H1024_STATIC
REPO=/home/lhotsko/RepoPeftData
SCR=/scratch/lhotsko
VARIANTS=(h512 h1024)
VARIANT=${VARIANTS[${SLURM_ARRAY_TASK_ID:-0}]}
V=$W/$VARIANT

if [[ $VARIANT == h512 ]]; then
    STATIC_CR=$SCR/BASELINES/hypernet_no_oracle_cr_test.json
    STATIC_IR=$SCR/BASELINES/hypernet_no_oracle_ir_test.json
    LORA_CKPT=$SCR/TRAINING_CHECKPOINTS/HYPERNET/full_repos/hypernet_best.pt
else
    H=/project/6095632/lhotsko/TRAINING_CHECKPOINTS/HYPERNET/no_oracle_h1024
    STATIC_CR=${H}_results/cr_test/results.json
    STATIC_IR=${H}_results/ir_test/results.json
    LORA_CKPT=$H/hypernet_best.pt
fi

module load StdEnv/2023 python/3.12 arrow
source $SCR/venvs/qwen-cu126-py312/bin/activate
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

echo "== variant $VARIANT  static: $STATIC_CR $STATIC_IR  lora ckpt: $LORA_CKPT"
rm -rf "$V/code" "$V/BASELINES" "$V/scratch_view" "$V/TARGET_TYPE_CALIB"
mkdir -p "$V/out" "$V/figs/paper" "$V/BASELINES" "$V/scratch_view" "$V/TARGET_TYPE_CALIB"

# --- shadow BASELINES / SCRATCH / TARGET_TYPE_CALIB ---------------------------
for f in "$SCR"/BASELINES/*; do ln -s "$f" "$V/BASELINES/$(basename "$f")"; done
ln -sfn "$STATIC_CR" "$V/BASELINES/hypernet_no_oracle_cr_test.json"
ln -sfn "$STATIC_IR" "$V/BASELINES/hypernet_no_oracle_ir_test.json"
for f in "$SCR"/*; do
    [[ $(basename "$f") == BASELINES ]] && continue
    ln -s "$f" "$V/scratch_view/$(basename "$f")"
done
ln -s "$V/BASELINES" "$V/scratch_view/BASELINES"
for f in /project/6095632/lhotsko/TARGET_TYPE_CALIB/*.json; do
    case $(basename "$f") in target_type_analysis_calibrated.json) continue;; esac
    ln -s "$(readlink -f "$f")" "$V/TARGET_TYPE_CALIB/$(basename "$f")"
done
ln -sfn "$STATIC_CR" "$V/TARGET_TYPE_CALIB/hypernet_no_oracle_cr_test.json"
ln -sfn "$STATIC_IR" "$V/TARGET_TYPE_CALIB/hypernet_no_oracle_ir_test.json"

# --- isolated code copy -------------------------------------------------------
for d in analysis evaluation hypernetwork RepoPeft_Paper/scripts; do
    mkdir -p "$V/code/$d"
    rsync -a --include '*/' --include '*.py' --exclude '*' --prune-empty-dirs \
        --exclude '__pycache__' --exclude 'outputs/' --exclude 'figures/' \
        "$REPO/$d/" "$V/code/$d/"
done
mkdir -p "$V/code/analysis/rebuttal/outputs" "$V/code/analysis/figures"
grep -rl --include='*.py' -e '/scratch/lhotsko/BASELINES' -e '/home/lhotsko/RepoPeftData' "$V/code" \
    | xargs -r sed -i -e "s#/scratch/lhotsko/BASELINES#$V/BASELINES#g" \
                      -e "s#/home/lhotsko/RepoPeftData#$V/code#g"
for f in analysis/run_tsne.py analysis/lora_comparison.py; do
    sed -i -e "s#^CHECKPOINT *=.*#CHECKPOINT   = \"$LORA_CKPT\"#" \
           -e "s#^OUTPUT_DIR *=.*#OUTPUT_DIR   = Path(\"$V/figs\")#" \
           -e "s#^PAPER_DIR *=.*#PAPER_DIR    = Path(\"$V/figs/paper\")#" "$V/code/$f"
done

export SCRATCH=$V/scratch_view
export BASELINES_DIR=$V/BASELINES
cd "$V/code"

run() {  # run <name> <cmd...>; keep going on failure, log status
    echo; echo "===== [$VARIANT] $1  $(date +%T)"
    shift
    if "$@"; then echo "----- ok"; else echo "----- FAILED ($?)"; fi
}

run extra python analysis/rebuttal/h1024_extra.py \
    --static "$V/BASELINES/hypernet_no_oracle_{split}.json" --out-dir "$V/out/extra"
run reanalysis python analysis/rebuttal/reanalysis.py \
    --baselines-dir "$V/BASELINES" --out-dir "$V/out/reanalysis"
run significance_followups python analysis/rebuttal/significance_followups.py \
    --out-dir "$V/out/significance_followups"
run paired_bootstrap python analysis/rebuttal/paired_bootstrap.py
run target_length python analysis/rebuttal/target_length_calibrated.py
run target_type env BASELINES_DIR="$V/TARGET_TYPE_CALIB" \
    python analysis/rebuttal/target_type_analysis.py
run leakage python analysis/rebuttal/leakage_analysis.py \
    --baselines-dir "$V/BASELINES" --out-dir "$V/out/leakage"
run memorization_extended python analysis/rebuttal/memorization_extended.py
run repo_size python analysis/rebuttal/repo_size_ablation.py \
    --baselines-dir "$V/BASELINES" \
    --drc-dir "$SCR/DRC_V1_FIM_BAN" --drc-stem drc --drc-split-suffix _fim_ban \
    --out-dir "$V/out/repo_size"
run error_breakdown python RepoPeft_Paper/scripts/generate_error_breakdown_v2.py \
    --results "$V/BASELINES/hypernet_no_oracle_cr_test.json" \
    --output "$V/figs/error_reclassification.pdf"
run tsne python analysis/run_tsne.py
run lora_comparison python analysis/lora_comparison.py

cp -r "$V/code/analysis/rebuttal/outputs" "$V/out/rebuttal_outputs"
echo; echo "Done: $(date)"
