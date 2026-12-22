#!/bin/bash
#SBATCH --job-name=c2l2_evo
#SBATCH --output=slurm_logs/c2l2_evo_%x_%j.out
#SBATCH --error=slurm_logs/c2l2_evo_%x_%j.err
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --account=def-yuntian

# P4: Code2LoRA-Evo v2 on T2.
#   STAGE=smoke                                    tiny run on 2 repos + eval
#   STAGE=train NAME=evo_v2 INIT=<static best.pt>  [EVO_EXTRA="--changelog 0"]
#   STAGE=eval  NAME=evo_v2 SPLIT=ir_test          own / recompute / memory_only / stale / none

set -euo pipefail
source scripts/slurm/common.sh
mkdir -p slurm_logs
export PYTHONUNBUFFERED=1 HF_HOME=$SCRATCH/REPO_DATASET/.hf_cache HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false

V2=/project/6095632/lhotsko/C2L_V2
EVO=$V2/evo
STAGE="${STAGE:-smoke}"
TR="python hypernetwork/code2lora_v2/train_evo.py"
EV="python evaluation/run_code2lora_v2_evo_eval.py"

case "$STAGE" in
smoke)
    $TR --repos-file $V2/g1/repos_smoke.txt --max-steps 6 --eval-every 6 --log-every 2 --val-keys 3 \
        ${INIT:+--init $INIT} --out-dir $EVO/_smoke
    for M in own recompute stale; do
        $EV --ckpt $EVO/_smoke/best.pt --split ir_val --max-repos 2 --per-repo 6 --ctx-mode $M \
            --out-dir $EVO/_smoke/eval_$M
    done
    ;;
train)
    NAME="${NAME:-evo_v2}"
    $TR ${INIT:+--init $INIT} --max-steps "${STEPS:-6000}" ${EVO_EXTRA:-} --out-dir $EVO/$NAME
    ;;
eval)
    NAME="${NAME:?}"; SPLIT="${SPLIT:-ir_test}"
    for M in ${MODES:-own recompute memory_only stale none}; do
        $EV --ckpt $EVO/$NAME/best.pt --split $SPLIT --per-repo "${PER_REPO:-30}" --clean \
            --ctx-mode $M --out-dir $EVO/eval/$NAME/${SPLIT}_$M
    done
    ;;
esac
