#!/bin/bash
# Emit one wake line whenever v2 jobs (or the v1 Static-on-Evo run) reach a final state,
# and when /home stops accepting writes (SLURM logs live there; a full /home kills jobs
# without a traceback). Used with monitored shell output by the polling loop.
#   bash scripts/slurm/c2l_v2/watch_jobs.sh [interval_seconds]

INTERVAL="${1:-300}"
SEEN=/project/6095632/lhotsko/C2L_V2/.watch_seen
touch "$SEEN"
while true; do
    NEW=$(sacct -u "$USER" -X -n -S now-2days --format=JobID%20,JobName%30,State%12 \
          | awk '$2 ~ /^(c2l2_|c2l_|g1|g2|g3|g4|p3|p4|p5|bctx|evo_ctx)/ && $3 !~ /PENDING|RUNNING|REQUEUED/ {print $1":"$2":"$3}' \
          | sort | comm -23 - <(sort "$SEEN"))
    if [ -n "$NEW" ]; then
        echo "$NEW" >> "$SEEN"
        echo "AGENT_LOOP_WAKE_c2l2 {\"prompt\":\"jobs finished: $(echo $NEW | tr '\n' ' ')\"}"
    fi
    rm -rf "$HOME/.cache/pip"
    if ! dd if=/dev/zero of="$HOME/RepoPeftData/slurm_logs/.quota_probe" bs=1M count=8 status=none 2>/dev/null; then
        echo "AGENT_LOOP_WAKE_c2l2 {\"prompt\":\"HOME QUOTA: /home rejects writes\"}"
    fi
    rm -f "$HOME/RepoPeftData/slurm_logs/.quota_probe"
    sleep "$INTERVAL"
done
