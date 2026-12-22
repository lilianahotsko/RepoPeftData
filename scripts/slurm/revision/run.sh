#!/bin/bash
set -euo pipefail
cd /home/lhotsko/RepoPeftData
: "${REV_ROOT:?Missing revision output root}"
export HF_HOME="$SCRATCH/REPO_DATASET/.hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_DATASETS_CACHE="$SLURM_TMPDIR/datasets" PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export HF_HUB_CACHE="$HF_HOME/hub" HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export SUITES="cr_test ir_test ood_test" NUM_SHARDS=2 MAX_INPUT_TOKENS=4096 MAX_NEW_TOKENS=64
export QNAS_PER_COMMIT_LIMIT=8 BATCH_SIZE=8
idx=${SLURM_ARRAY_TASK_ID:-0}
unset CKPT OUT_DIR PREDICTIONS_OUT TARGET_MARKER
echo "Mode $1 task $idx job $SLURM_JOB_ID on $(hostname) at $(date)"
case "$1" in
  constant)
    source scripts/slurm/common.sh
    splits=(cr_test ir_test)
    split=${splits[$idx]}
    python analysis/rebuttal/adapter_swap_static.py --split "$split" --condition train_mean \
      --checkpoint "$CKPT_DIR/HYPERNET/no_oracle/hypernet_best.pt" --splits-dir "$SPLITS_DIR" \
      --output "$REV_ROOT/train_mean_$split.json"
    ;;
  replay)
    source scripts/slurm/common.sh
    python hypernetwork/train_code2lora_static_v2.py --all-train-commits \
      --train-commits-parquet "$SPLITS_DIR/commit_parquet_hf_v2/commits/train.parquet" \
      --train-qnas-parquet "$SPLITS_DIR/commit_parquet_hf_smartcap/qna/train.parquet" \
      --replay-manifest "$REV_ROOT/exposure.json" --output-dir "$REV_ROOT/replay" \
      --rank 16 --alpha 32 --head-hidden-dim 1024 --epochs 3 --lr 5e-5 \
      --max-seq-len 4096 --lm-micro-batch 1 --max-qna-per-snapshot 8 \
      --skip-eval --log-every-iters 200 --seed 3407
    ;;
  fft_train)
    export OUT_DIR="$REV_ROOT/fft_train" EPOCHS=3 EPOCHS_PER_JOB=1 BATCH_SIZE=1 GRAD_ACCUM=32
    export MAX_SEQ_LEN=4096 LR=2e-5 QNA_PARQUET="$SCRATCH/REPO_DATASET/commit_parquet_hf_smartcap/qna/train.parquet"
    if (( $2 > 1 )); then
      test -s "$OUT_DIR/resume_state.pt"
      test -s "$OUT_DIR/checkpoint-ep$(( $2 - 2 ))/config.json"
    fi
    bash scripts/slurm/c2l_v2/fft_evo.sh
    test -s "$OUT_DIR/checkpoint-ep$(( $2 - 1 ))/config.json"
    ;;
  static8k)
    export OUT_ROOT="$REV_ROOT/static8k" MAX_SEQ_LENGTH=8192 BATCH_SIZE=1 GRAD_ACCUM=32
    bash scripts/slurm/retrain_static_eos.sh
    ;;
  static8k_rag)
    export MODEL_PATH="$REV_ROOT/static8k/FFT_EOS/final" OUT_DIR="$REV_ROOT/static8k/results"
    export MAX_INPUT_TOKENS=16384 MAX_NEW_TOKENS=128
    bash scripts/slurm/rerun_fft_rag_fim_ban.sh
    ;;
  replay_eval|slora6k|fft_eval|fft_rag)
    export OUT_DIR="$REV_ROOT/$1"
    export PREDICTIONS_OUT="$OUT_DIR/preds.jsonl"
    mkdir -p "$OUT_DIR"
    case "$1" in
      replay_eval)
        export CKPT="$REV_ROOT/replay/head.replay.pt"
        exec bash scripts/slurm/eval_code2lora_static_v2_sharded.sh ;;
      slora6k)
        export METHOD=slora CKPT=/project/6095632/lhotsko/SLORA_V2_MATCHED/h100_v2_irtrain_3ep/adapter-6000 ;;
      fft_eval)
        export METHOD=fft CKPT="$REV_ROOT/fft_train/final" ;;
      fft_rag)
        # RAG loads BASE_MODEL directly. Supply the trained FFT weights and tokenizer.
        export METHOD=rag BASE_MODEL="$REV_ROOT/fft_train/final" RAG_TOP_K=3 RAG_MAX_CONTEXT_TOKENS=1536
        export RAG_CACHE_DIR="$SCRATCH/RAG_CHUNK_CACHE_AST_COMMITS" RAG_HYBRID=1
        if (( idx / NUM_SHARDS == 2 )); then
          export RAG_CACHE_DIR="$SCRATCH/RAG_CHUNK_CACHE_COMMITS_OOD" RAG_HYBRID=0
        fi ;;
    esac
    bash scripts/slurm/eval_baselines_v2_sharded.sh
    ;;
  *) exit 2 ;;
esac
