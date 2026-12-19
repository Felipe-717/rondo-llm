#!/usr/bin/env bash
# One tmux session "rondo" for the whole English run. Left: scripts/pod_en.sh with live output.
# Right: GPU, disk and RAM every 5 s. Attach any time with: tmux attach -t rondo  (detach: Ctrl-b d)
# Usage: bash scripts/pod_en_tmux.sh [all|setup|smoke|full]   (default all). Variables (ROOT, MAX_HOURS...) are inherited.
set -euo pipefail
cd "$(dirname "$0")/.."
SESSION=${TMUX_SESSION:-rondo}
ROOT=${ROOT:-/workspace/rondo-en}
command -v tmux >/dev/null || { apt-get update -qq && apt-get install -y -qq tmux; }
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session '$SESSION' already exists: tmux attach -t $SESSION" >&2; exit 1
fi
mkdir -p "$ROOT/logs"
LOG=$ROOT/logs/session.log
tmux new-session -d -s "$SESSION" -n run \
  "bash scripts/pod_en.sh ${1:-all} 2>&1 | tee -a '$LOG'; echo \"EXIT=\${PIPESTATUS[0]}\" | tee -a '$LOG'; exec bash"
tmux split-window -h -l 60 -t "$SESSION:run" \
  "watch -n 5 \"nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader; df -h '$ROOT' | tail -1; free -h | sed -n 2p; ls -t '$ROOT/logs' | head -3\""
tmux select-pane -t "$SESSION:run.0"
echo "started: tmux attach -t $SESSION   (full log: $LOG)"
