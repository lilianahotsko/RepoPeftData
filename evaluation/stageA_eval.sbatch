#!/bin/bash
# Stage A eval-only probe: answer the 99 human-eval sample commits with the
# EXISTING evo multitask GRU checkpoint, for BOTH question framings:
#   baseline = original verbatim-detail QA (qna_qa_hf_v2)
#   probe    = conceptual/understanding QA (qna_qa_stageA_concept)
# No retraining. Same checkpoint, same commits -> clean A/B on question framing.
#SBATCH --job-name=stageA_qa
#SBATCH --output=slurm_logs/stageA_qa_%j.out
#SBATCH --error=slurm_logs/stageA_qa_%j.err
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --account=def-yuntian_gpu

set -euo pipefail
module purge 2>/dev/null || true
module load StdEnv/2023 python/3.12 gcc/12.3 cuda/12.6 arrow
source /scratch/lhotsko/venvs/qwen-cu126-py312/bin/activate
cd /home/lhotsko/RepoPeftData
mkdir -p slurm_logs
export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$HF_HOME/hub}"

CKPT=/project/def-yuntian/lhotsko/TRAINING_CHECKPOINTS/CODE2LORA_GRU/c2l_evo_multitask_joint/gru_head.best.pt
COMMITS_DIR=/scratch/lhotsko/REPO_DATASET/commit_parquet_hf_v2
BASELINE_QNAS=/scratch/lhotsko/REPO_DATASET/qna_qa_hf_v2
PROBE_QNAS=/project/def-yuntian/lhotsko/REPO_DATASET/qna_qa_stageA_concept
STAGEA=Code2LoRADemo/human_eval/stageA
RESTRICT="$STAGEA/restrict_keys.jsonl"
SUITES="cr_test ir_test"

# Fresh predictions each run (eval appends in 'a' mode).
rm -f "$STAGEA"/preds_baseline_*.jsonl "$STAGEA"/preds_probe_*.jsonl
rm -f "$STAGEA"/eval_baseline/*.json "$STAGEA"/eval_probe/*.json 2>/dev/null || true

run_arm () {
    local arm="$1" qnas="$2"
    for SUITE in $SUITES; do
        echo "===== arm=$arm suite=$SUITE ====="
        python evaluation/run_code2lora_gru_v2_eval.py \
            --checkpoint "$CKPT" \
            --commits-dir "$COMMITS_DIR" \
            --qnas-dir "$qnas" \
            --suite "$SUITE" \
            --tasks assert_rhs qa \
            --restrict-keys "$RESTRICT" \
            --qnas-per-commit-limit 8 \
            --max-input-tokens 4096 \
            --max-new-tokens 128 \
            --batch-size 8 \
            --bootstrap 0 \
            --output-dir "$STAGEA/eval_${arm}" \
            --predictions-out "$STAGEA/preds_${arm}_${SUITE}.jsonl" \
            --method-label "code2lora_gru_${arm}"
    done
}

run_arm baseline "$BASELINE_QNAS"
run_arm probe    "$PROBE_QNAS"

echo "===== Stage A eval DONE ====="
wc -l "$STAGEA"/preds_*.jsonl || true
