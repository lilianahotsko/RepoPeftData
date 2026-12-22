#!/bin/bash
#SBATCH --job-name=c2l2_g1
#SBATCH --output=slurm_logs/c2l2_g1_%x_%j.out
#SBATCH --error=slurm_logs/c2l2_g1_%x_%j.err
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --account=def-yuntian

# G1 signal check on T1 (oracle-context gap; per-repo distilled LoRA vs shared LoRA).
#   STAGE=smoke    sbatch --time=00:40:00 scripts/slurm/c2l_v2/g1.sh
#   STAGE=evals    base / oracle on ir_val (G1 repos + 150-repo sample) and cr_val
#   STAGE=shared   shared LoRA (ce_kl and ce) on all T1 train items, then eval
#   STAGE=perrepo  per-repo LoRA on the 40 G1 repos (ce_kl+digest, ce), then eval

set -euo pipefail
source scripts/slurm/common.sh
mkdir -p slurm_logs
export PYTHONUNBUFFERED=1 HF_HOME=$SCRATCH/REPO_DATASET/.hf_cache HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false

V2=/project/6095632/lhotsko/C2L_V2
G1=$V2/g1
STAGE="${STAGE:-smoke}"
EV="python evaluation/run_crossfile_eval.py --task t1"
TR="python hypernetwork/code2lora_v2/train_lora_baseline.py --task t1"
R40=$G1/repos40.txt

case "$STAGE" in
smoke)
    S=$G1/_smoke; R=$G1/repos_smoke.txt
    $EV --split ir_val --repos-file $R --per-repo 4 --cond base --out-dir $S/base
    $EV --split ir_val --repos-file $R --per-repo 4 --cond oracle --out-dir $S/oracle
    $TR --mode shared --repos-file $R --max-items 48 --objective ce_kl --log-every 2 --out-dir $S/shared
    $EV --split ir_val --repos-file $R --per-repo 4 --cond adapter --adapter $S/shared/adapter.pt --out-dir $S/shared_eval
    $TR --mode per_repo --repos-file $R --objective ce_kl --digest-lm-weight 0.5 --epochs 1 --log-every 2 --out-dir $S/perrepo
    $EV --split ir_val --repos-file $R --per-repo 4 --cond adapter --adapter $S/perrepo --out-dir $S/perrepo_eval
    ;;
evals)
    for C in base oracle; do
        $EV --split ir_val --repos-file $R40 --cond $C --out-dir $G1/eval/ir_val40/$C
        $EV --split ir_val --max-repos 150 --per-repo 20 --cond $C --out-dir $G1/eval/ir_val150/$C
        $EV --split cr_val --per-repo 40 --cond $C --out-dir $G1/eval/cr_val/$C
    done
    ;;
shared)
    OBJ="${OBJ:-ce_kl}"
    $TR --mode shared --objective $OBJ --epochs 1 --out-dir $G1/slora_$OBJ
    $EV --split ir_val --repos-file $R40 --cond adapter --adapter $G1/slora_$OBJ/adapter.pt --out-dir $G1/eval/ir_val40/slora_$OBJ
    $EV --split cr_val --per-repo 40 --cond adapter --adapter $G1/slora_$OBJ/adapter.pt --out-dir $G1/eval/cr_val/slora_$OBJ
    ;;
perrepo)
    OBJ="${OBJ:-ce_kl}"; DLM="${DLM:-0.5}"; EP="${EP:-4}"
    NAME=plora_${OBJ}_d${DLM}
    $TR --mode per_repo --repos-file $R40 --objective $OBJ --digest-lm-weight $DLM --epochs $EP --lr 3e-4 --out-dir $G1/$NAME
    $EV --split ir_val --repos-file $R40 --cond adapter --adapter $G1/$NAME --out-dir $G1/eval/ir_val40/$NAME
    ;;
fallback)
    # G1 fallback: CrossCodeEval-style oracle (definition source + usage examples) and
    # shorter prefixes (1,024 tokens).
    for SPL in "ir_val --repos-file $R40" "ir_val --max-repos 150 --per-repo 20" "cr_val --per-repo 40"; do
        case "$SPL" in *repos40*) TAG=ir_val40;; *max-repos*) TAG=ir_val150;; *) TAG=cr_val;; esac
        $EV --split $SPL --cond oracle --oracle-field oracle_context_v2 --out-dir $G1/eval/$TAG/oracle_v2
        $EV --split $SPL --cond base --max-prompt-tokens 1024 --out-dir $G1/eval/$TAG/base_p1024
        $EV --split $SPL --cond oracle --oracle-field oracle_context_v2 --max-prompt-tokens 3072 --max-ctx-tokens 2048 --out-dir $G1/eval/$TAG/oracle_v2_p1024
    done
    ;;
esac
