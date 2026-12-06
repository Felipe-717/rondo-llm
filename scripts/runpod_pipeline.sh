#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TRITON_F32_DEFAULT=ieee
RUN_DIR=${RUN_DIR:-/workspace/rondo-run}
CONFIG=${CONFIG:-configs/rondo-fla-200m.json}
MAX_BYTES=${MAX_BYTES:-50000000}; MAX_DOCS=${MAX_DOCS:-40000}
STEPS=${STEPS:-1000}; ACCUM_STEPS=${ACCUM_STEPS:-1}
EVAL_EVERY=${EVAL_EVERY:-100}; LOG_EVERY=${LOG_EVERY:-10}; CKPT_EVERY=${CKPT_EVERY:-100}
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
require() { [[ -n "$2" ]] || { echo "Set $1 before this stage" >&2; return 1; }; }
verify_dir() { python -m scripts.verify_data "$1"; }
setup() {
  # The requirements file pins a workstation-local torch wheel, unavailable on the pod.
  python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
  local req; req=$(mktemp); trap 'rm -f "$req"' RETURN
  sed '/^torch @ file:/d' requirements-torch29.txt > "$req"
  python -m pip install -r "$req" datasets matplotlib
  python -c 'import torch, importlib.metadata as m; print("torch", torch.__version__, "cuda", torch.version.cuda, "fla", m.version("flash-linear-attention")); assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False), "native CUDA bf16 required"; assert hasattr(torch.optim, "Muon"), "torch.optim.Muon required"; print(torch.cuda.get_device_name())'
}
verify() { python -m pytest tests/test_fla_gdn.py -q -rs; }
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
  python scripts/train_prepared.py --config "$CONFIG" --manifest "$PRIMARY" --checkpoint "$RUN_DIR/probe.pt" --steps 20 --accum-steps "$ACCUM_STEPS" --log-file "$RUN_DIR/probe.jsonl" --log-every 1 --precision bf16 "${MIX[@]}"
}
train() {
  mix_args
  local attempt rc output
  for attempt in 0 1 2 3; do
    local resume=(); [[ ! -f "$CHECKPOINT" ]] || resume=(--resume)
    output="$RUN_DIR/logs/train-attempt-$attempt.log"
    rc=0
    python scripts/train_prepared.py --config "$CONFIG" --manifest "$PRIMARY" --checkpoint "$CHECKPOINT" --steps "$STEPS" --accum-steps "$ACCUM_STEPS" --checkpoint-every "$CKPT_EVERY" --log-file "$RUN_DIR/train.jsonl" --log-every "$LOG_EVERY" --eval-every "$EVAL_EVERY" --precision bf16 "${MIX[@]}" "${resume[@]}" 2>&1 | tee "$output" || rc=$?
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
  python scripts/sft.py --config "$CONFIG" --pretrained "$CHECKPOINT" --data "$RUN_DIR/sft.jsonl" --output "$RUN_DIR/sft.pt" --steps "$SFT_STEPS" --log-file "$RUN_DIR/sft-log.jsonl"
  python scripts/sample.py --config "$CONFIG" --checkpoint "$RUN_DIR/sft.pt" --prompts-file scripts/sample_prompts.txt --chat --output "$RUN_DIR/sft-samples.jsonl"
}
dpo_data() {
  require DPO_REVISION "$DPO_REVISION"; require DPO_LICENSE "$DPO_LICENSE"
  local config=(); [[ -z "$DPO_CONFIG" ]] || config=(--config "$DPO_CONFIG")
  python scripts/acquire_sft.py --repo "$DPO_REPO" "${config[@]}" --revision "$DPO_REVISION" --license "$DPO_LICENSE" --split train_prefs --format preference --max-examples "$DPO_MAX_EXAMPLES" --output "$RUN_DIR/dpo.jsonl" --download
}
dpo() { python scripts/dpo.py --config "$CONFIG" --sft "$RUN_DIR/sft.pt" --data "$RUN_DIR/dpo.jsonl" --output "$RUN_DIR/dpo.pt" --steps "$DPO_STEPS" --log-file "$RUN_DIR/dpo-log.jsonl"; }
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
run_stage() {
  local stage=$1 fn=${1//-/_}; [[ "$fn" != eval ]] || fn=eval_stage
  "$fn" 2>&1 | tee -a "$RUN_DIR/logs/$stage.log"
}
case "${1:-}" in
  setup|verify|probe|data|train|eval|sample|sft-data|sft|dpo-data|dpo|books|style|anneal|report) run_stage "$1" ;;
  all-pretrain) for stage in setup verify data probe train eval sample report; do run_stage "$stage"; done ;;
  *) echo 'Usage: runpod_pipeline.sh {setup|verify|probe|data|train|eval|sample|sft-data|sft|dpo-data|dpo|books|style|anneal|report|all-pretrain}' >&2; exit 2 ;;
esac
