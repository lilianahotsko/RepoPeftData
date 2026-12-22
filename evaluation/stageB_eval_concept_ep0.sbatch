#!/bin/bash
# Stage B interim eval: the NEWLY-trained conceptual adapter at EPOCH 0
#   adapter_concept_ep0 = c2l_evo_concept/gru_head.ep0.pt (stable snapshot)
#   on the DE-LEAKED conceptual QA (concept_v2), same 99 sample commits.
# Directly comparable to the old joint checkpoint control:
#   adapter_v2 (old joint)  = 0.182 corr / 26% grounding
#   base_v2    (frozen base)= 0.059 corr /  1% grounding
# Runs in parallel with the ongoing training (reads ep0.pt only, no writes).
#SBATCH --job-name=stageB_ev0
#SBATCH --output=slurm_logs/stageB_ev0_%j.out
#SBATCH --error=slurm_logs/stageB_ev0_%j.err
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

CKPT=/project/def-yuntian/lhotsko/TRAINING_CHECKPOINTS/CODE2LORA_GRU/c2l_evo_concept/gru_head.ep0.pt
COMMITS_DIR=/scratch/lhotsko/REPO_DATASET/commit_parquet_hf_v2
CONCEPT_V2=/project/def-yuntian/lhotsko/REPO_DATASET/qna_qa_stageA_concept_v2
STAGEA=Code2LoRADemo/human_eval/stageA
RESTRICT="$STAGEA/restrict_keys.jsonl"
SUITES="cr_test ir_test"
ARM=concept_ep0

rm -f "$STAGEA"/preds_${ARM}_*.jsonl
rm -f "$STAGEA"/eval_${ARM}/*.json 2>/dev/null || true

for SUITE in $SUITES; do
    echo "===== adapter_${ARM} suite=$SUITE ====="
    python evaluation/run_code2lora_gru_v2_eval.py \
        --checkpoint "$CKPT" \
        --commits-dir "$COMMITS_DIR" \
        --qnas-dir "$CONCEPT_V2" \
        --suite "$SUITE" \
        --tasks assert_rhs qa \
        --restrict-keys "$RESTRICT" \
        --qnas-per-commit-limit 8 \
        --max-input-tokens 4096 --max-new-tokens 128 --batch-size 8 \
        --bootstrap 0 \
        --output-dir "$STAGEA/eval_${ARM}" \
        --predictions-out "$STAGEA/preds_${ARM}_${SUITE}.jsonl" \
        --method-label "code2lora_gru_${ARM}"
done

echo "===== Stage B ep0 eval DONE ====="
wc -l "$STAGEA"/preds_${ARM}_*.jsonl || true
