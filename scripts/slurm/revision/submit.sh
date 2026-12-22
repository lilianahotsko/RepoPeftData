#!/bin/bash
# Submit once. Each stage is logged immediately, including partial submissions.
set -euo pipefail
cd /home/lhotsko/RepoPeftData
export REV_ROOT=/project/6095632/lhotsko/C2L_REVISION_20261219
mkdir "$REV_ROOT"
mkdir "$REV_ROOT/logs"
python3 - "$REV_ROOT" <<'PY'
import json, re, sys
from pathlib import Path
log = Path('slurm_logs/train_c2l_gru_v2_14168429.out').read_text()
rows = re.findall(r'^\[ep0 repo(\d+)/400=([^\]]+)\].*? ex=(\d+)', log, re.M)[:160]
assert [int(i) for i, _, _ in rows] == list(range(1, 161))
assert sum(int(n) for _, _, n in rows) == 96265
Path(sys.argv[1], 'exposure.json').write_text(json.dumps([(r, int(n)) for _, r, n in rows], indent=2))
PY
submit_revision_job() {
    local name=$1 duration=$2 array=$3 parent=$4
    shift 4
    local opts=()
    if [[ $array != - ]]; then opts+=("--array=$array"); fi
    if [[ $parent != - ]]; then opts+=("--dependency=afterok:$parent" --kill-on-invalid-dep=yes); fi
    local jid
    jid=$(sbatch --parsable --account=rrg-yuntian --gres=gpu:h100:1 --cpus-per-task=8 \
      --mem=128G --time="$duration" --job-name="rev_$name" --export=ALL \
      --output="$REV_ROOT/logs/%x_%A_%a.out" --error="$REV_ROOT/logs/%x_%A_%a.err" \
      "${opts[@]}" scripts/slurm/revision/run.sh "$@")
    last_job=${jid%%;*}
    [[ $last_job =~ ^[0-9]+$ ]]
    printf '%s\t%s\t%s\t%s\t%s\n' "$last_job" "$name" "$duration" "$array" "$parent" | tee -a "$REV_ROOT/jobs.tsv"
}
submit_revision_job constant 00:45:00 0-1 - constant
submit_revision_job slora6k 02:55:00 0-5%2 - slora6k
submit_revision_job replay 09:00:00 - - replay
submit_revision_job replay_eval 02:55:00 0-5%2 "$last_job" replay_eval
submit_revision_job fft_ep1 12:00:00 - - fft_train 1
submit_revision_job fft_ep2 12:00:00 - "$last_job" fft_train 2
submit_revision_job fft_ep3 12:00:00 - "$last_job" fft_train 3
fft_final=$last_job
submit_revision_job fft_eval 02:55:00 0-5%2 "$fft_final" fft_eval
submit_revision_job fft_rag 06:00:00 0-5%2 "$fft_final" fft_rag
submit_revision_job static8k 12:00:00 0-1 - static8k
submit_revision_job static8k_rag 02:55:00 0,2 "${last_job}_1" static8k_rag
