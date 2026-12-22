#!/bin/bash
# Stage A decisive control:
#   adapter_v2 = evo GRU adapter answering the DE-LEAKED conceptual QA (concept_v2)
#   base_v1    = frozen base model (no adapter) on the ORIGINAL concept QA
#   base_v2    = frozen base model (no adapter) on the DE-LEAKED concept QA
# Same 99 sample commits throughout. The comparison adapter_v2 vs base_v2 says
# whether the apparent QA signal is real repo knowledge in the adapter.
#SBATCH --job-name=stageA_ctrl
#SBATCH --output=slurm_logs/stageA_ctrl_%j.out
#SBATCH --error=slurm_logs/stageA_ctrl_%j.err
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
CONCEPT_V1=/project/def-yuntian/lhotsko/REPO_DATASET/qna_qa_stageA_concept
CONCEPT_V2=/project/def-yuntian/lhotsko/REPO_DATASET/qna_qa_stageA_concept_v2
STAGEA=Code2LoRADemo/human_eval/stageA
RESTRICT="$STAGEA/restrict_keys.jsonl"
SUITES="cr_test ir_test"

rm -f "$STAGEA"/preds_adapter_v2_*.jsonl "$STAGEA"/preds_base_v1_*.jsonl "$STAGEA"/preds_base_v2_*.jsonl
rm -f "$STAGEA"/eval_adapter_v2/*.json 2>/dev/null || true

echo "########## adapter_v2 (GRU adapter on de-leaked concept_v2) ##########"
for SUITE in $SUITES; do
    echo "===== adapter_v2 suite=$SUITE ====="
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
        --output-dir "$STAGEA/eval_adapter_v2" \
        --predictions-out "$STAGEA/preds_adapter_v2_${SUITE}.jsonl" \
        --method-label "code2lora_gru_adapter_v2"
done

echo "########## base_v1 (frozen base, original concept) ##########"
python evaluation/stageA_base_eval.py \
    --qnas-dir "$CONCEPT_V1" --suites $SUITES \
    --restrict-keys "$RESTRICT" \
    --out-prefix "$STAGEA/preds_base_v1" \
    --max-input-tokens 4096 --max-new-tokens 128 --batch-size 8 \
    --method-label base_v1

echo "########## base_v2 (frozen base, de-leaked concept_v2) ##########"
python evaluation/stageA_base_eval.py \
    --qnas-dir "$CONCEPT_V2" --suites $SUITES \
    --restrict-keys "$RESTRICT" \
    --out-prefix "$STAGEA/preds_base_v2" \
    --max-input-tokens 4096 --max-new-tokens 128 --batch-size 8 \
    --method-label base_v2

echo "===== Stage A control DONE ====="
wc -l "$STAGEA"/preds_adapter_v2_*.jsonl "$STAGEA"/preds_base_v1_*.jsonl "$STAGEA"/preds_base_v2_*.jsonl || true
