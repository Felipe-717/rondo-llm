#!/usr/bin/env bash
# English Rondo run on one RunPod pod: setup, smoke test, then 1B-token pretraining and post-training.
# Usage: bash scripts/pod_en.sh {setup|smoke|full|all}   (all = setup, smoke, full; stops on the first failure)
# Start it with scripts/pod_en_tmux.sh so everything runs in one tmux session with live logs.
# Each stage logs to $ROOT/logs/<phase>-<stage>.log and leaves a .done marker: rerunning skips finished
# stages and resumes pretraining from its checkpoint.
set -euo pipefail
cd "$(dirname "$0")/.."
export PROFILE=en SEED=${SEED:-0} VARIANT=${VARIANT:-x3} PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CONFIG=${CONFIG:-configs/rondo-es-196m.json}
# RunPod's interactive shells set HF_HOME=/workspace/.cache/huggingface, SSH commands do not:
# pin one cache so the tokenizer and benchmark sets are found from any shell.
export HF_HOME=${POD_HF_HOME:-/root/.cache/huggingface}
ROOT=${ROOT:-/workspace/rondo-en}
LOGS=$ROOT/logs
WINDOWS=${WINDOWS:-64}          # 512-token windows per optimizer step, as in the first 4090 run
MAX_HOURS=${MAX_HOURS:-30}      # refuse the full run if the smoke throughput projects more pretraining hours
MIN_FREE_GB=${MIN_FREE_GB:-40}  # free container disk required before the full run
mkdir -p "$LOGS"
R() { bash scripts/rondo_es.sh "$@"; }

step() {  # step <name> <command...>: skip if done, log with timestamps, stop the run on failure
  local name=$1; shift
  if [[ -f "$LOGS/$name.done" ]]; then echo "=== skip $name (done)"; return; fi
  echo "=== $(date '+%F %T') START $name"
  local t=$SECONDS
  "$@" 2>&1 | tee "$LOGS/$name.log"
  touch "$LOGS/$name.done"
  echo "=== $(date '+%F %T') END $name ($((SECONDS - t)) s)"
}

paths() {  # paths <phase>: data, chat and run directories for that phase
  export DATA=$ROOT/$1/data CHAT_DATA=$ROOT/$1/chat RUN=$ROOT/$1/run
  export REASONING=$CHAT_DATA/reasoning
}

setup() {
  step setup env RUN_DIR="$ROOT/pipeline" bash scripts/runpod_pipeline.sh setup
  step verify env RUN_DIR="$ROOT/pipeline" bash scripts/runpod_pipeline.sh verify
  step tokenizer R tokenizer
}

last_metric() {  # last_metric <train.jsonl> <key>
  python - "$1" "$2" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
rows = [r for r in rows if sys.argv[2] in r]
print(rows[-1][sys.argv[2]] if rows else "")
PY
}

probe() {  # largest micro-batch that fits: 20 updates each, OOM only skips a candidate
  local mb out
  for mb in ${MICRO_BATCHES:-32 16 8 4}; do
    out=$ROOT/smoke/probe-mb$mb
    rm -rf "$out"
    echo "probe micro-batch $mb"
    if RUN=$out MICRO_BATCH=$mb ACCUM_STEPS=$((WINDOWS / mb > 0 ? WINDOWS / mb : 1)) \
        R train --max-run-steps 20 > "$LOGS/smoke-probe-mb$mb.log" 2>&1; then
      echo "MICRO_BATCH=$mb" > "$ROOT/batch.env"
      echo "ACCUM_STEPS=$((WINDOWS / mb > 0 ? WINDOWS / mb : 1))" >> "$ROOT/batch.env"
      echo "fits: micro-batch $mb, $(last_metric "$out/train.jsonl" tokens_per_sec) tok/s," \
           "$(last_metric "$out/train.jsonl" peak_mem_gb) GB peak"
      return
    fi
    grep -qi "out of memory" "$LOGS/smoke-probe-mb$mb.log" || { tail -30 "$LOGS/smoke-probe-mb$mb.log"; return 1; }
    echo "micro-batch $mb: out of memory"
  done
  echo "no micro-batch fits" >&2; return 1
}

orca_review() {  # 50 rows to check by hand: the extracted integer has no independent key
  python - "$CHAT_DATA/orca-en.jsonl" "$ROOT/orca-review.md" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")][:50]
with open(sys.argv[2], "w", encoding="utf-8") as out:
    for i, r in enumerate(rows, 1):
        q, a = r["messages"][0]["content"], r["messages"][-1]["content"]
        out.write(f"## {i}. answer = {r['answer']}\n\n**Q:** {q}\n\n**A:** {a}\n\n")
print(f"{len(rows)} rows in {sys.argv[2]}")
PY
}

smoke() {
  paths smoke
  export TARGET=4000000  # the probe and the smoke pretraining plan over the small smoke corpus
  local s
  # About 12 MB of text per source (~3M tokens each), enough for a 4M-token smoke pretraining.
  for s in edu-en dclm cosmo wiki-en math; do
    step smoke-$s env EDU_EN_BYTES=12000000 DCLM_BYTES=12000000 COSMO_BYTES=12000000 \
      WIKI_EN_BYTES=12000000 MATH_BYTES=12000000 bash scripts/rondo_es.sh "$s" --download
  done
  step smoke-prepare R prepare
  step smoke-probe probe
  # shellcheck disable=SC1091
  source "$ROOT/batch.env"; export MICRO_BATCH ACCUM_STEPS
  step smoke-train R train
  step smoke-eval R eval
  step smoke-bench env BENCH_OUTPUT="$RUN/bench.json" bash scripts/rondo_es.sh bench --limit 16
  step smoke-sft-data env SFT_ROWS=20000 SFT_EXAMPLES=200 SFT_HOLDOUT=20 EVERYDAY_ROWS=500 bash scripts/rondo_es.sh sft-data --download
  step smoke-dpo-data env DPO_ROWS=20000 DPO_EXAMPLES=100 DPO_HOLDOUT=10 bash scripts/rondo_es.sh dpo-data --download
  step smoke-gsm-en env GSM_EXAMPLES=200 GSM_HOLDOUT=20 bash scripts/rondo_es.sh gsm-en --download
  step smoke-orca-en env ORCA_ROWS=20000 ORCA_EXAMPLES=500 ORCA_HOLDOUT=50 bash scripts/rondo_es.sh orca-en --download
  step smoke-orca-review orca_review
  step smoke-sft R sft --steps 30
  step smoke-reasoning-data env REASONING_EXAMPLES=200 REASONING_HOLDOUT=20 GRPO_STEPS=4 bash scripts/rondo_es.sh reasoning-data
  step smoke-sft-reasoning env TRACE_STEPS=30 bash scripts/rondo_es.sh sft-reasoning
  step smoke-grpo env GRPO_STEPS=4 GRPO_EVAL=4 GRPO_SAVE=4 GRPO_VAL=2 bash scripts/rondo_es.sh grpo
  step smoke-dpo R dpo --steps 10
  step smoke-eval-stages env EVAL_TOKENS=32 bash scripts/rondo_es.sh eval-stages
  step smoke-summary summary
}

summary() {  # throughput, projected hours, filter counts; refuses the full run if it does not fit
  local tps hours free
  tps=$(last_metric "$ROOT/smoke/run/train.jsonl" tokens_per_sec)
  hours=$(python -c "print(round(1e9 / float('$tps') / 3600, 1))")
  free=$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc 0-9)
  {
    echo "SMOKE OK $(date '+%F %T')"
    cat "$ROOT/batch.env"
    echo "tokens/s: $tps  ->  1B tokens in about $hours h of pretraining"
    echo "free disk: ${free} GB"
    echo "acceptance per chat source:"
    grep -h '"filters"' "$LOGS"/smoke-*-data.log "$LOGS"/smoke-gsm-en.log "$LOGS"/smoke-orca-en.log || true
    echo "review by hand before trusting Orca: $ROOT/orca-review.md"
  } | tee "$ROOT/smoke-summary.txt"
  python -c "import sys; sys.exit(float('$hours') > float('$MAX_HOURS'))" \
    || { echo "projected $hours h exceeds MAX_HOURS=$MAX_HOURS" >&2; return 1; }
  (( free >= MIN_FREE_GB )) || { echo "only ${free} GB free, need $MIN_FREE_GB" >&2; return 1; }
}

full() {
  paths full
  local s
  # shellcheck disable=SC1091
  # FULL_TARGET, not TARGET: with "all" the smoke phase has already exported TARGET=4000000.
  source "$ROOT/batch.env"; export MICRO_BATCH ACCUM_STEPS TARGET=${FULL_TARGET:-1000000000}
  # Serial acquisition: each source excludes text already taken by the previous ones.
  for s in edu-en dclm cosmo wiki-en math; do step full-$s R "$s" --download; done
  step full-prepare R prepare
  step full-plan R plan
  if [[ -f "$RUN/train.jsonl" && ! -f "$LOGS/full-train.done" ]]; then
    step full-train R train --resume
  else
    step full-train R train
  fi
  step full-eval R eval
  step full-bench-base R bench
  step full-sft-data R sft-data --download
  step full-dpo-data R dpo-data --download
  step full-gsm-en R gsm-en --download
  step full-orca-en R orca-en --download
  step full-orca-review orca_review
  step full-sft R sft
  step full-reasoning-data R reasoning-data
  step full-sft-reasoning R sft-reasoning
  step full-grpo R grpo
  step full-dpo R dpo
  step full-eval-stages R eval-stages
  step full-bench-grpo env BENCH_CHECKPOINT="$RUN/grpo.pt" BENCH_OUTPUT="$RUN/bench-grpo.json" bash scripts/rondo_es.sh bench
  step full-export export_run
}

export_run() {  # one tar to pull with scp before stopping the pod (container disk is not persistent)
  local out=$ROOT/rondo-en-export.tar
  tar -cf "$out" -C "$ROOT" --exclude='*/data' --exclude='*/chat/*.jsonl' full/run logs smoke-summary.txt orca-review.md batch.env
  ls -l "$out"; sha256sum "$out"
}

case "${1:-}" in
  setup) setup ;;
  smoke) smoke ;;
  full) full ;;
  all) setup; smoke; full ;;
  summary) summary ;;
  *) echo "Usage: bash scripts/pod_en.sh {setup|smoke|full|all}" >&2; exit 2 ;;
esac
echo "=== $(date '+%F %T') FINISHED $1"
