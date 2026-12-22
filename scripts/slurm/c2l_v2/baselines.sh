#!/bin/bash
#SBATCH --job-name=c2l2_base
#SBATCH --output=slurm_logs/c2l2_base_%x_%A_%a.out
#SBATCH --error=slurm_logs/c2l2_base_%x_%A_%a.err
#SBATCH --time=08:00:00
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --account=def-yuntian

# P3 baselines on the test splits. One array task per (task, split).
#   STAGE=ctx      inference-only: base, oracle, rag (BM25 rg1), longctx (all digests, 28K)
#                  sbatch --array=0-4 --export=ALL,STAGE=ctx scripts/slurm/c2l_v2/baselines.sh
#   STAGE=adapter  a trained LoRA (ADAPTER=file or per-repo dir, NAME=label)
#   STAGE=t3gen    T3 function bodies for base / rag (then evaluation/t3_exec/run_exec.py)
# MODEL overrides the backbone (e.g. a local 7B path); outputs go to eval/<model tag>/.

set -euo pipefail
source scripts/slurm/common.sh
mkdir -p slurm_logs
export PYTHONUNBUFFERED=1 HF_HOME=$SCRATCH/REPO_DATASET/.hf_cache HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false

V2=/project/6095632/lhotsko/C2L_V2
STAGE="${STAGE:-ctx}"
MODEL="${MODEL:-Qwen/Qwen2.5-Coder-1.5B}"
MTAG="${MTAG:-qwen1.5b}"
COMBOS=("t1 ir_test" "t1 cr_test" "t1 ood_test" "t4 test" "t2 ir_test")
read -r TASK SPLIT <<< "${COMBOS[${SLURM_ARRAY_TASK_ID:-0}]}"
O=$V2/eval/$MTAG/$TASK/$SPLIT
EV="python evaluation/run_crossfile_eval.py --task $TASK --split $SPLIT --model $MODEL"

case "$STAGE" in
ctx)
    for C in ${CONDS:-base oracle rag longctx}; do
        [[ -f $O/$C/metrics_shard0of1.json ]] && continue
        case $C in
            base|oracle) $EV --cond $C --out-dir $O/$C ;;
            rag)         $EV --cond oracle --oracle-field rag_context --out-dir $O/rag ;;
            longctx)     $EV --cond longctx --max-ctx-tokens 28000 --max-prompt-tokens 32000 \
                             --batch-size 4 --out-dir $O/longctx ;;
        esac
    done
    ;;
adapter)
    NAME="${NAME:?}"
    $EV --cond adapter --adapter "${ADAPTER:?}" --out-dir $O/$NAME
    ;;
t3gen)
    T=$V2/eval/$MTAG/t3/test
    E3="python evaluation/run_crossfile_eval.py --task t3 --split test --model $MODEL --gen body"
    $E3 --cond base --out-dir $T/base
    $E3 --cond oracle --oracle-field rag_context --out-dir $T/rag
    ;;
esac
