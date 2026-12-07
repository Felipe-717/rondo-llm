#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export PIP_BREAK_SYSTEM_PACKAGES=1  # disposable pod image with an externally-managed system Python (PEP 668)
export PYTHONUNBUFFERED=1  # progress lines reach tmux/tee immediately
# The trainer requires this to be set and records it in checkpoints; tf32 dots are fast on Ampere/Ada. verify uses ieee for the FLA test tolerances.
export TRITON_F32_DEFAULT=${TRITON_F32_DEFAULT:-tf32}
RUN_DIR=${RUN_DIR:-/workspace/rondo-run}
CONFIG=${CONFIG:-configs/rondo-fla-200m.json}
MAX_BYTES=${MAX_BYTES:-50000000}; MAX_DOCS=${MAX_DOCS:-40000}
STEPS=${STEPS:-1000}; MICRO_BATCHES=${MICRO_BATCHES:-"4 8 16 32"}
TOKENS_TARGET=${TOKENS_TARGET:-}; MAX_HOURS=${MAX_HOURS:-}; AUTO_STOP=${AUTO_STOP:-0}
SFT_REPO=${SFT_REPO:-HuggingFaceTB/smol-smoltalk}; SFT_CONFIG=${SFT_CONFIG:-}
SFT_REVISION=${SFT_REVISION:-}; SFT_LICENSE=${SFT_LICENSE:-}; SFT_MAX_EXAMPLES=${SFT_MAX_EXAMPLES:-10000}; SFT_STEPS=${SFT_STEPS:-500}
DPO_REPO=${DPO_REPO:-HuggingFaceH4/ultrafeedback_binarized}; DPO_CONFIG=${DPO_CONFIG:-}
DPO_REVISION=${DPO_REVISION:-}; DPO_LICENSE=${DPO_LICENSE:-}; DPO_MAX_EXAMPLES=${DPO_MAX_EXAMPLES:-10000}; DPO_STEPS=${DPO_STEPS:-200}
SECONDARY_REPO=${SECONDARY_REPO:-HuggingFaceTB/smollm-corpus}; SECONDARY_CONFIG=${SECONDARY_CONFIG:-cosmopedia-v2}
SECONDARY_REVISION=${SECONDARY_REVISION:-}; SECONDARY_LICENSE=${SECONDARY_LICENSE:-}; SECONDARY_MAX_BYTES=${SECONDARY_MAX_BYTES:-$MAX_BYTES}; SECONDARY_MAX_DOCS=${SECONDARY_MAX_DOCS:-$MAX_DOCS}
SECONDARY_MANIFEST=${SECONDARY_MANIFEST:-$RUN_DIR/secondary-prepared/manifest.json}; SECONDARY_FRACTION=${SECONDARY_FRACTION:-0.25}
BOOKS_DIR=${BOOKS_DIR:-}; AUTHOR=${AUTHOR:-}; BOOKS_RIGHTS=${BOOKS_RIGHTS:-}; BOOKS_LANGUAGE=${BOOKS_LANGUAGE:-en}
PRIMARY="$RUN_DIR/prepared/manifest.json"; CHECKPOINT="$RUN_DIR/pretrain.pt"
mkdir -p "$RUN_DIR/logs"
auto_stop() {
  if [[ "$AUTO_STOP" == 1 ]]; then
    if command -v runpodctl >/dev/null 2>&1 && [[ -n "${RUNPOD_POD_ID:-}" ]]; then
      echo "AUTO_STOP: stopping pod $RUNPOD_POD_ID with runpodctl"
      runpodctl stop pod "$RUNPOD_POD_ID" || echo 'AUTO_STOP: pod stop failed' >&2
    else
      echo 'AUTO_STOP: runpodctl or RUNPOD_POD_ID unavailable; pod not stopped' >&2
    fi
  fi
}
trap auto_stop EXIT
require() { [[ -n "$2" ]] || { echo "Set $1 before this stage" >&2; return 1; }; }
verify_dir() { python -m scripts.verify_data "$1"; }
setup() {
  # The requirements file pins a workstation-local torch wheel, unavailable on the pod.
  # Keep a preinstalled torch 2.9.1 of any CUDA build (the pod image may ship cu130); otherwise install the measured cu128 wheel.
  local keep_cuda_libs
  if python -c 'import sys, torch; sys.exit(torch.__version__.split("+")[0] != "2.9.1")' 2>/dev/null; then
    echo "Using preinstalled torch $(python -c 'import torch; print(torch.__version__)')"
    keep_cuda_libs=0  # its CUDA libraries come with it; the pinned cu12 nvidia-* wheels would mix two CUDA stacks
  else
    keep_cuda_libs=1
    python -m pip install --no-cache-dir torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
  fi
  local req; req=$(mktemp); trap 'rm -f "$req"' RETURN
  sed '/^torch @ file:/d' requirements-torch29.txt > "$req"
  [[ "$keep_cuda_libs" == 1 ]] || sed -i '/^nvidia-/d' "$req"
  python -m pip install --no-cache-dir -r "$req" datasets matplotlib
  python -c 'import torch, importlib.metadata as m; print("torch", torch.__version__, "cuda", torch.version.cuda, "fla", m.version("flash-linear-attention")); assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False), "native CUDA bf16 required"; assert hasattr(torch.optim, "Muon"), "torch.optim.Muon required"; print(torch.cuda.get_device_name())'
}
verify() { TRITON_F32_DEFAULT=ieee python -m pytest tests/test_fla_gdn.py -q -rs; }
data() {
  python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download('HuggingFaceTB/SmolLM-135M', revision='741998987a281c7f2bdeb0cecb39ae57446e71df', allow_patterns=['config.json', 'merges.txt', 'special_tokens_map.json', 'tokenizer.json', 'tokenizer_config.json', 'vocab.json'])
PY
  if [[ -f "$PRIMARY" ]]; then
    verify_dir "$(dirname "$PRIMARY")"
  else
    if [[ ! -f "$RUN_DIR/acquired/acquisition_manifest.json" ]]; then
      python scripts/acquire_data.py --revision 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9 --output-dir "$RUN_DIR/acquired" --max-bytes "$MAX_BYTES" --max-documents "$MAX_DOCS" --validation-fraction 0.02 --download
    fi
    python scripts/prepare_data.py --train-input "$RUN_DIR/acquired/train.jsonl" --validation-input "$RUN_DIR/acquired/validation.jsonl" --output "$(dirname "$PRIMARY")" --source-name HuggingFaceFW/fineweb-edu:sample-10BT --source-revision 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9 --source-license ODC-By-1.0
    verify_dir "$(dirname "$PRIMARY")"
  fi
  if [[ -f "$SECONDARY_MANIFEST" ]]; then
    verify_dir "$(dirname "$SECONDARY_MANIFEST")"
  else
    require SECONDARY_REVISION "$SECONDARY_REVISION"; require SECONDARY_LICENSE "$SECONDARY_LICENSE"
    if [[ ! -f "$RUN_DIR/secondary-acquired/acquisition_manifest.json" ]]; then
      python scripts/acquire_data.py --repo "$SECONDARY_REPO" --config "$SECONDARY_CONFIG" --revision "$SECONDARY_REVISION" --license "$SECONDARY_LICENSE" --synthesize-ids --output-dir "$RUN_DIR/secondary-acquired" --max-bytes "$SECONDARY_MAX_BYTES" --max-documents "$SECONDARY_MAX_DOCS" --validation-fraction 0.02 --download
    fi
    python scripts/prepare_data.py --train-input "$RUN_DIR/secondary-acquired/train.jsonl" --validation-input "$RUN_DIR/secondary-acquired/validation.jsonl" --output "$(dirname "$SECONDARY_MANIFEST")" --source-name "$SECONDARY_REPO:$SECONDARY_CONFIG" --source-revision "$SECONDARY_REVISION" --source-license "$SECONDARY_LICENSE"
    verify_dir "$(dirname "$SECONDARY_MANIFEST")"
  fi
}
mix_args() { MIX=(); if [[ -f "$SECONDARY_MANIFEST" ]]; then MIX=(--secondary-manifest "$SECONDARY_MANIFEST" --secondary-fraction "$SECONDARY_FRACTION"); fi; }
probe() {
  mix_args
  local mb dir rc failed=0
  local -a candidates=()
  for mb in $MICRO_BATCHES; do
    [[ "$mb" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid micro-batch: $mb" >&2; return 1; }
    [[ " ${candidates[*]} " != *" $mb "* ]] || { echo "Duplicate micro-batch: $mb" >&2; return 1; }
    dir="$RUN_DIR/probe/mb$mb"
    [[ ! -e "$dir" ]] || { echo "Probe directory already exists: $dir; move it before repeating" >&2; return 1; }
    candidates+=("$mb")
  done
  ((${#candidates[@]})) || { echo 'No probe candidates' >&2; return 1; }
  for mb in "${candidates[@]}"; do
    dir="$RUN_DIR/probe/mb$mb"; mkdir -p "$dir"; rc=0
    python scripts/train_prepared.py --config "$CONFIG" --manifest "$PRIMARY" --checkpoint "$dir/checkpoint.pt" --steps 15 --micro-batch "$mb" --accum-steps 1 --log-file "$dir/train.jsonl" --log-every 1 --precision bf16 "${MIX[@]}" 2>&1 | tee "$dir/output.log" || rc=$?
    rm -f "$dir"/checkpoint.pt*  # each probe checkpoint is ~1.8 GB; only the JSONL and status are needed
    if [[ $rc -eq 0 ]]; then echo ok > "$dir/status"
    elif grep -Eiq 'out of memory|cuda_error_out_of_memory' "$dir/output.log"; then echo oom > "$dir/status"
    else echo error > "$dir/status"; failed=1; break
    fi
  done
  python - "$RUN_DIR" "${candidates[@]}" <<'PY'
import json, pathlib, statistics, sys
root = pathlib.Path(sys.argv[1])
summary = []
for value in sys.argv[2:]:
    directory = root / 'probe' / ('mb' + value)
    if not (directory / 'status').exists():
        continue
    status = (directory / 'status').read_text().strip()
    records = []
    if (directory / 'train.jsonl').exists():
        with (directory / 'train.jsonl').open(encoding='utf-8') as source:
            records = [r for line in source if (r := json.loads(line)).get('type') == 'train']
    steady = records[3:]
    speeds = [r['tokens_per_sec'] for r in steady if r.get('tokens_per_sec') is not None]
    peaks = [r['peak_mem_gb'] for r in records if r.get('peak_mem_gb') is not None]
    valid = [r['valid_tokens_per_step'] for r in steady if r.get('valid_tokens_per_step') is not None]
    if status == 'ok' and not speeds:
        status = 'error'
    result = {'micro_batch': int(value), 'tokens_per_sec': statistics.mean(speeds) if speeds else None,
              'peak_mem_gb': max(peaks) if peaks else None, 'status': status}
    if valid:
        result['valid_tokens_per_step'] = statistics.mean(valid)
    summary.append(result)
(root / 'probe-summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
successful = [r for r in summary if r['status'] == 'ok']
best = root / 'best-micro-batch'
if successful:
    best.write_text(str(max(successful, key=lambda r: r['tokens_per_sec'])['micro_batch']) + '\n', encoding='utf-8')
else:
    best.unlink(missing_ok=True)
if not successful or any(r['status'] == 'error' for r in summary):
    sys.exit(1)
PY
  [[ $failed -eq 0 ]]
}
train() {
  mix_args
  local attempt rc output micro_batch accum_steps steps eval_every ckpt_every log_every
  micro_batch=${MICRO_BATCH:-}; if [[ -z "$micro_batch" && -f "$RUN_DIR/best-micro-batch" ]]; then micro_batch=$(<"$RUN_DIR/best-micro-batch"); fi
  micro_batch=${micro_batch:-8}
  [[ "$micro_batch" =~ ^[1-9][0-9]*$ ]] || { echo 'MICRO_BATCH must be a positive integer' >&2; return 1; }
  accum_steps=${ACCUM_STEPS:-$((64 / micro_batch > 0 ? 64 / micro_batch : 1))}
  [[ "$accum_steps" =~ ^[1-9][0-9]*$ ]] || { echo 'ACCUM_STEPS must be a positive integer' >&2; return 1; }
  steps=$STEPS
  if [[ -n "$TOKENS_TARGET" ]]; then
    steps=$(python - "$TOKENS_TARGET" "$micro_batch" "$accum_steps" "$RUN_DIR/probe-summary.json" <<'PY'
import json, math, pathlib, sys
target, batch, accum = map(int, sys.argv[1:4])
if target <= 0:
    raise ValueError('TOKENS_TARGET must be positive')
tokens_per_window = 400.0
source = 'default assumption'
path = pathlib.Path(sys.argv[4])
if path.exists():
    for candidate in json.loads(path.read_text(encoding='utf-8')):
        if candidate['micro_batch'] == batch and candidate['status'] == 'ok' and candidate.get('valid_tokens_per_step', 0) > 0:
            tokens_per_window = candidate['valid_tokens_per_step'] / batch
            source = 'probe estimate'
            break
print(f'Estimated tokens per window: {tokens_per_window:.2f} ({source}); estimated steps for {target} valid tokens', file=sys.stderr)
print(math.ceil(target / (batch * accum * tokens_per_window)))
PY
    ) || return 1
    echo "Estimated STEPS=$steps for TOKENS_TARGET=$TOKENS_TARGET"
  fi
  [[ "$steps" =~ ^[1-9][0-9]*$ ]] || { echo 'STEPS must be a positive integer' >&2; return 1; }
  eval_every=${EVAL_EVERY:-$((steps / 50 > 0 ? steps / 50 : 1))}; ckpt_every=${CKPT_EVERY:-$((steps / 50 > 0 ? steps / 50 : 1))}; log_every=${LOG_EVERY:-$((steps / 100 > 0 ? steps / 100 : 1))}
  local -a limit=(); [[ -z "$MAX_HOURS" ]] || limit=(timeout "${MAX_HOURS}h")
  for attempt in 0 1 2 3; do
    local resume=(); [[ ! -f "$CHECKPOINT" ]] || resume=(--resume)
    output="$RUN_DIR/logs/train-attempt-$attempt.log"
    rc=0
    "${limit[@]}" python scripts/train_prepared.py --config "$CONFIG" --manifest "$PRIMARY" --checkpoint "$CHECKPOINT" --steps "$steps" --micro-batch "$micro_batch" --accum-steps "$accum_steps" --checkpoint-every "$ckpt_every" --log-file "$RUN_DIR/train.jsonl" --log-every "$log_every" --eval-every "$eval_every" --precision bf16 "${MIX[@]}" "${resume[@]}" 2>&1 | tee "$output" || rc=$?
    if [[ $rc -eq 124 ]]; then echo 'Training timed out; resume from the last checkpoint' >&2; return "$rc"; fi
    if [[ $rc -eq 0 ]] && grep -Eq 'stop_reason=(planned_steps|dataset_exhausted|source_exhausted)( |$)' "$output"; then return 0; fi
    echo "Training attempt $attempt failed or stopped unexpectedly (exit $rc)" >&2
  done
  return 1
}
eval_stage() { python scripts/evaluate_fla.py --config "$CONFIG" --checkpoint "$CHECKPOINT" --manifest "$PRIMARY" --output-json "$RUN_DIR/eval.json"; }
sample() { python scripts/sample.py --config "$CONFIG" --checkpoint "$CHECKPOINT" --prompts-file scripts/sample_prompts.txt --output "$RUN_DIR/samples.jsonl"; }
sft_data() {
  require SFT_REVISION "$SFT_REVISION"; require SFT_LICENSE "$SFT_LICENSE"
  local config=(); [[ -z "$SFT_CONFIG" ]] || config=(--config "$SFT_CONFIG")
  python scripts/acquire_sft.py --repo "$SFT_REPO" "${config[@]}" --revision "$SFT_REVISION" --license "$SFT_LICENSE" --max-examples "$SFT_MAX_EXAMPLES" --output "$RUN_DIR/sft.jsonl" --download
}
sft() {
  python scripts/sft.py --config "$CONFIG" --pretrained "$CHECKPOINT" --data "$RUN_DIR/sft.jsonl" --output "$RUN_DIR/sft.pt" --steps "$SFT_STEPS" --micro-batch "${SFT_MICRO_BATCH:-16}" --accum-steps "${SFT_ACCUM:-2}" --eval-every "${SFT_EVAL_EVERY:-100}" --save-every "${SFT_SAVE_EVERY:-300}" --log-file "$RUN_DIR/sft-log.jsonl"
  python scripts/sample.py --config "$CONFIG" --checkpoint "$RUN_DIR/sft.pt" --prompts-file scripts/sample_prompts.txt --chat --output "$RUN_DIR/sft-samples.jsonl"
}
dpo_data() {
  require DPO_REVISION "$DPO_REVISION"; require DPO_LICENSE "$DPO_LICENSE"
  local config=(); [[ -z "$DPO_CONFIG" ]] || config=(--config "$DPO_CONFIG")
  python scripts/acquire_sft.py --repo "$DPO_REPO" "${config[@]}" --revision "$DPO_REVISION" --license "$DPO_LICENSE" --split train_prefs --format preference --max-examples "$DPO_MAX_EXAMPLES" --output "$RUN_DIR/dpo.jsonl" --download
}
dpo() { python scripts/dpo.py --config "$CONFIG" --sft "$RUN_DIR/sft.pt" --data "$RUN_DIR/dpo.jsonl" --output "$RUN_DIR/dpo.pt" --steps "$DPO_STEPS" --micro-batch "${DPO_MICRO_BATCH:-8}" --accum-steps "${DPO_ACCUM:-4}" --eval-every "${DPO_EVAL_EVERY:-50}" --save-every "${DPO_SAVE_EVERY:-100}" --log-file "$RUN_DIR/dpo-log.jsonl"; }
books() {
  require BOOKS_DIR "$BOOKS_DIR"; require AUTHOR "$AUTHOR"; require BOOKS_RIGHTS "$BOOKS_RIGHTS"
  python scripts/prepare_books.py --input-dir "$BOOKS_DIR" --output "$RUN_DIR/books.jsonl" --author "$AUTHOR" --rights-statement "$BOOKS_RIGHTS" --language "$BOOKS_LANGUAGE"
  python scripts/build_style_sft.py --input "$RUN_DIR/books.jsonl" --output "$RUN_DIR/style.jsonl" --language "$BOOKS_LANGUAGE"
}
style() { python scripts/sft.py --config "$CONFIG" --pretrained "$RUN_DIR/sft.pt" --data "$RUN_DIR/style.jsonl" --output "$RUN_DIR/style.pt" --epochs 1 --lr-muon 0.001 --lr-adamw 0.00001 --val-fraction 0 --log-file "$RUN_DIR/style-log.jsonl"; }
anneal() {
  require SECONDARY_MANIFEST "$SECONDARY_MANIFEST"
  [[ -f "$SECONDARY_MANIFEST" ]] || { echo 'Prepare the secondary manifest first' >&2; return 1; }
  echo 'Annealing is unavailable: train_prepared cannot load weights into a fresh run or change mixture on resume. Trainer support is required.' >&2
  return 1
}
report() {
  local extra=(); [[ ! -f "$RUN_DIR/sft-log.jsonl" ]] || extra=(--log2 "$RUN_DIR/sft-log.jsonl")
  python scripts/plot_training.py --log "$RUN_DIR/train.jsonl" "${extra[@]}" --output-dir "$RUN_DIR/plots"
  { printf '# Run summary\n\n## Evaluation\n\n```json\n'; cat "$RUN_DIR/eval.json"; printf '\n```\n\n## Training\n\n```json\n'; cat "$RUN_DIR/plots/summary.json"; printf '\n```\n'; } > "$RUN_DIR/RESUMEN.md"
}
export_stage() {
  # Container disk only: bundle every deliverable into one tar so it can be pulled off the pod with scp before the pod is stopped.
  local f out="$RUN_DIR/rondo-export.tar"; local -a files=()
  for f in pretrain.pt sft.pt dpo.pt style.pt train.jsonl sft-log.jsonl dpo-log.jsonl style-log.jsonl eval.json samples.jsonl sft-samples.jsonl RESUMEN.md probe-summary.json plots logs; do
    [[ -e "$RUN_DIR/$f" ]] && files+=("$f") || true
  done
  ((${#files[@]})) || { echo 'Nothing to export' >&2; return 1; }
  tar -cf "$out" -C "$RUN_DIR" "${files[@]}"
  ls -l "$out"; sha256sum "$out"
  echo "Download with: scp -P <port> root@<host>:$out ."
}
run_stage() {
  local stage=$1 fn=${1//-/_}; [[ "$fn" != eval ]] || fn=eval_stage; [[ "$fn" != export ]] || fn=export_stage
  "$fn" 2>&1 | tee -a "$RUN_DIR/logs/$stage.log"
}
case "${1:-}" in
  setup|verify|probe|data|train|eval|sample|sft-data|sft|dpo-data|dpo|books|style|anneal|report|export) run_stage "$1" ;;
  all-pretrain) for stage in setup verify data probe train eval sample report; do run_stage "$stage"; done ;;
  all) for stage in setup verify data probe train eval sample report sft-data sft dpo-data dpo report export; do run_stage "$stage"; done ;;
  *) echo 'Usage: runpod_pipeline.sh {setup|verify|probe|data|train|eval|sample|sft-data|sft|dpo-data|dpo|books|style|anneal|report|export|all-pretrain|all}' >&2; exit 2 ;;
esac
