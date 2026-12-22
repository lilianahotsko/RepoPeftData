#!/bin/bash
#SBATCH --job-name=c2l2_g2
#SBATCH --output=slurm_logs/c2l2_g2_%x_%j.out
#SBATCH --error=slurm_logs/c2l2_g2_%x_%j.err
#SBATCH --time=08:00:00
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --account=def-yuntian

# G2 representation pilot (100 training repos) for Code2LoRA-Static v2.
#   STAGE=smoke                                   all representations, a few steps each
#   STAGE=train REPR=tokens OBJ=ce_kl SWAP=0      one pilot run -> $V2/g2/<name>
#   STAGE=eval  NAME=<run name>                   own/swap/none/constant on cr_val + ir_val

set -euo pipefail
source scripts/slurm/common.sh
mkdir -p slurm_logs
export PYTHONUNBUFFERED=1 HF_HOME=$SCRATCH/REPO_DATASET/.hf_cache HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false

V2=/project/6095632/lhotsko/C2L_V2
G2=$V2/g2
STAGE="${STAGE:-smoke}"
TR="python hypernetwork/code2lora_v2/train_static.py --task t1"
EV="python evaluation/run_code2lora_v2_eval.py --task t1"

case "$STAGE" in
smoke)
    for R in pooled files tokens constant; do
        $TR --repr $R --objective ce_kl --swap-weight 0.5 --repos-file $V2/g1/repos_smoke.txt \
            --max-steps 8 --eval-every 8 --log-every 2 --val-repos 2 --val-per-repo 2 \
            --steps-per-group 2 --out-dir $G2/_smoke/$R
    done
    $EV --ckpt $G2/_smoke/tokens/best.pt --split cr_val --max-repos 2 --per-repo 3 --ctx-mode own --out-dir $G2/_smoke/eval_own
    $EV --ckpt $G2/_smoke/tokens/best.pt --split cr_val --max-repos 2 --per-repo 3 --ctx-mode swap --out-dir $G2/_smoke/eval_swap
    ;;
train)
    REPR="${REPR:-tokens}"; OBJ="${OBJ:-ce_kl}"; SWAP="${SWAP:-0}"; STEPS="${STEPS:-3000}"
    NAME="${NAME:-${REPR}_${OBJ}_s${SWAP}}"
    $TR --repr $REPR --objective $OBJ --swap-weight $SWAP --repos-file $G2/repos100.txt \
        --max-steps $STEPS --eval-every 500 ${TRAIN_EXTRA:-} --out-dir $G2/$NAME
    ;;
eval)
    NAME="${NAME:?}"; CK=$G2/$NAME/best.pt
    for M in own swap none constant; do
        $EV --ckpt $CK --split cr_val --per-repo 40 --ctx-mode $M --out-dir $G2/eval/$NAME/cr_val_$M
        $EV --ckpt $CK --split ir_val --repos-file $G2/repos100.txt --per-repo 20 --clean --ctx-mode $M --out-dir $G2/eval/$NAME/ir_val_$M
    done
    ;;
esac
