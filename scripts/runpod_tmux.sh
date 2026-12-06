#!/usr/bin/env bash
# One tmux session: left pane runs the pipeline stage(s) with live logs and ETA, right pane shows GPU and disk.
# Usage: bash scripts/runpod_tmux.sh [stage ...]   (default: all)   Attach with: tmux attach -t rondo
set -euo pipefail
cd "$(dirname "$0")/.."
SESSION=${TMUX_SESSION:-rondo}
RUN_DIR=${RUN_DIR:-/workspace/rondo-run}
command -v tmux >/dev/null || { apt-get update -qq && apt-get install -y -qq tmux; }
mkdir -p "$RUN_DIR/logs"
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session '$SESSION' already exists: tmux attach -t $SESSION" >&2
  exit 1
fi
STAGES=${*:-all}
tmux new-session -d -s "$SESSION" -n run   "set -o pipefail; bash scripts/runpod_pipeline.sh $STAGES 2>&1 | tee -a '$RUN_DIR/logs/session.log'; echo \"PIPELINE_EXIT=\$?\" | tee -a '$RUN_DIR/logs/session.log'; exec bash"
tmux split-window -h -t "$SESSION:run"   "watch -n 5 \"nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader; df -h /workspace | tail -1; free -h | sed -n 2p\""
tmux select-pane -t "$SESSION:run.0"
echo "started: tmux attach -t $SESSION"
