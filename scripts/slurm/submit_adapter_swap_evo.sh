#!/bin/bash
# Conditioning ablations for the reported Code2LoRA-Evo checkpoint, via
# eval_code2lora_gru_v2_sharded.sh --ctx-mode (see evaluate_suite in
# evaluation/run_code2lora_gru_v2_eval.py). Counterpart of adapter_swap_static.sh.
#
#   own     re-run of the reported eval on cr_test (reproducibility + predictions)
#   swap    another repo's GRU context at the same relative history position
#   mean    one context averaged over every commit of every repo in the suite
#   frozen  the repo's own context after its first commit, never updated
#   geometry  adapter / context geometry over the cr_test repos (no scoring)
#
#   bash scripts/slurm/submit_adapter_swap_evo.sh

set -euo pipefail
cd /home/lhotsko/RepoPeftData

export CKPT="${CKPT:-$SCRATCH/TRAINING_CHECKPOINTS/CODE2LORA_GRU/h100_v2_gru_3ep/gru_head.best.pt}"
OUT="${OUT:-/project/6095632/lhotsko/ADAPTER_SWAP_EVO}"
TIME="${TIME:-04:00:00}"
export NUM_SHARDS=4
mkdir -p "$OUT" slurm_logs

submit() {  # mode suites [predictions]
    local mode=$1 suites=$2 preds=${3:-}
    local n=$(( $(wc -w <<< "$suites") * NUM_SHARDS - 1 ))
    mkdir -p "$OUT/$mode"
    CTX_MODE=$mode SUITES="$suites" OUT_DIR="$OUT/$mode" \
    PREDICTIONS_OUT=${preds:+$OUT/$mode/preds.jsonl} \
        sbatch --parsable --time="$TIME" --job-name="evo_ctx_$mode" \
        --array=0-$n scripts/slurm/eval_code2lora_gru_v2_sharded.sh
}

echo "own    $(submit own 'cr_test' preds)"
echo "swap   $(submit swap 'cr_test ir_test ood_test' preds)"
echo "mean   $(submit mean 'cr_test ir_test')"
echo "frozen $(submit frozen 'cr_test ir_test')"
echo "geom   $(CTX_MODE=own SUITES=cr_test NUM_SHARDS=1 OUT_DIR="$OUT/geometry" \
    GEOMETRY_OUT="$OUT/geometry/geometry_cr_test.json" \
    sbatch --parsable --time=01:00:00 --job-name=evo_ctx_geom \
    --array=0 scripts/slurm/eval_code2lora_gru_v2_sharded.sh)"
