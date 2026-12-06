#!/usr/bin/env bash
# One tmux session: left pane runs the pipeline stages in order with live logs and ETA, right pane shows GPU, disk and RAM.
# Usage: bash scripts/runpod_tmux.sh [stage ...]   (default: all)   Attach with: tmux attach -t rondo
# Environment variables set when calling this script (RUN_DIR, MAX_BYTES, ...) are inherited by the pipeline.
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
LOG="$RUN_DIR/logs/session.log"
RUNNER="$RUN_DIR/logs/run-stages.sh"
cat > "$RUNNER" <<EOF
#!/usr/bin/env bash
cd "$PWD"
rc=0
for st in ${*:-all}; do
  bash scripts/runpod_pipeline.sh "\$st" 2>&1 | tee -a "$LOG"
  rc=\${PIPESTATUS[0]}
  [ "\$rc" -eq 0 ] || break
done
echo "PIPELINE_EXIT=\$rc" | tee -a "$LOG"
exec bash
EOF
tmux new-session -d -s "$SESSION" -n run "bash $RUNNER"
tmux split-window -h -t "$SESSION:run" \
  "watch -n 5 \"nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader; df -h / | tail -1; free -h | sed -n 2p\""
tmux select-pane -t "$SESSION:run.0"
echo "started: tmux attach -t $SESSION"
