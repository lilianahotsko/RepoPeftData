#!/bin/bash
# ============================================================
# Text2LoRA Code-SFT (v2 data, 7 target modules) retrained with
# an EOS appended to every target and the prefix left-truncated
# so the "### Target:" marker and the target always survive the
# inp_max_len cut (T2L_EOS_LEFT_TRUNC=1 in train_code_sft.py).
# Same config / data / schedule as train_text2lora_code_sft_v2_full7.sh.
#
# Submit: sbatch scripts/slurm/train_text2lora_code_sft_v2_full7_eos.sh
# ============================================================
#SBATCH --job-name=t2l-sft-full7-eos
#SBATCH --account=def-yuntian
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=128G
#SBATCH --time=16:00:00
#SBATCH --output=slurm_logs/t2l_sft_full7_eos_%j.out
#SBATCH --error=slurm_logs/t2l_sft_full7_eos_%j.err

set -euo pipefail
source scripts/slurm/common.sh
mkdir -p slurm_logs

export HF_HOME="${HF_HOME:-$SCRATCH/REPO_DATASET/.hf_cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

export T2L_DIR="${T2L_DIR:-$(pwd)/baselines/text2lora_moved}"
CONFIG="$T2L_DIR/configs/repopeft_code_sft_v2_full7.yaml"
export T2L_SAVE_ROOT="${T2L_SAVE_ROOT:-/project/6095632/lhotsko/T2L_FAIR/sft}"
export T2L_RUN_NAME="${T2L_RUN_NAME:-code_sft_v2_full7_eos_${SLURM_JOB_ID}}"
export T2L_EOS_LEFT_TRUNC=1
mkdir -p "$T2L_SAVE_ROOT"

export PYTHONPATH="$T2L_DIR/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=true
export WANDB_PROJECT=repopeft_text2lora_code_sft_v2_full7_eos
export WANDB_MODE=offline
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "==== Text2LoRA Code-SFT v2 full7 (EOS + left-trunc) ===="
echo "Job ID   : $SLURM_JOB_ID"
echo "Config   : $CONFIG"
echo "Run dir  : $T2L_SAVE_ROOT/$T2L_RUN_NAME"
echo "Start    : $(date)"

python baselines/text2lora/train_code_sft.py "$CONFIG"

echo "==== Done: $(date) ===="
