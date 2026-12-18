#!/usr/bin/env bash
# Separate, explicit stages. No provisioning, installations or automatic downloads.
set -euo pipefail
cd "$(dirname "$0")/.."
export TRITON_F32_DEFAULT=${TRITON_F32_DEFAULT:-ieee}
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
DATA=${DATA:-data/rondo-es-pilot}
CHAT_DATA=${CHAT_DATA:-$DATA}
REASONING=${REASONING:-$CHAT_DATA/reasoning}
CONFIG=${CONFIG:-configs/rondo-es-pilot.json}
VARIANT=${VARIANT:-x3}
SEED=${SEED:-0}
# Token weights per source, first is primary. Two-source pilots: MIX="web=80 wiki=20".
MIX=${MIX:-web=45 edu=20 wiki=15 books=10 en=10}
RUN=${RUN:-runs/$(basename "$CONFIG" .json)/$VARIANT-s$SEED}
stage=${1:-help}
if (( $# )); then shift; fi

case "$stage" in
  tokenizer)
    python - <<'PY'
from huggingface_hub import snapshot_download
from rondo.data import TOKENIZER_NAME, TOKENIZER_REVISION
from scripts.acquire_spanish import training_tokenizer
snapshot_download(TOKENIZER_NAME, revision=TOKENIZER_REVISION, allow_patterns=[
    "config.json", "merges.txt", "special_tokens_map.json", "tokenizer.json",
    "tokenizer_config.json", "vocab.json"])
t = training_tokenizer()
print(TOKENIZER_NAME, TOKENIZER_REVISION, len(t))
PY
    ;;
  web|wiki|edu|books|en|sft-data|dpo-data)
    case "$stage" in
      web) options=(web --output "$DATA/web" --max-rows "${WEB_ROWS:-1000}" --max-bytes "${WEB_BYTES:-5000000}") ;;
      wiki) options=(wiki --output "$DATA/wiki" --max-rows "${WIKI_ROWS:-750}" --max-bytes "${WIKI_BYTES:-6000000}") ;;
      edu) options=(edu --output "$DATA/edu" --max-rows "${EDU_ROWS:-20000}" --max-bytes "${EDU_BYTES:-2000000}") ;;
      books) options=(books --output "$DATA/books" --max-rows "${BOOKS_ROWS:-2000}" --max-bytes "${BOOKS_BYTES:-1000000}") ;;
      en) options=(en --output "$DATA/en" --max-rows "${EN_ROWS:-1000}" --max-bytes "${EN_BYTES:-1000000}") ;;
      sft-data) options=(sft --output "$CHAT_DATA/sft.jsonl" --max-rows "${SFT_ROWS:-15000}" --max-examples "${SFT_EXAMPLES:-512}") ;;
      dpo-data) options=(dpo --output "$CHAT_DATA/dpo.jsonl" --max-rows "${DPO_ROWS:-16401}" --max-examples "${DPO_EXAMPLES:-256}") ;;
    esac
    python -m scripts.acquire_spanish "${options[@]}" "$@"
    ;;
  prepare)
    python -m scripts.prepare_spanish "$DATA" "$@"
    ;;
  plan|train)
    flags=()
    if [[ "$stage" == train ]]; then flags+=(--train); fi
    python -m scripts.train_spanish --config "$CONFIG" --data "$DATA" --output "$RUN" \
      --variant "$VARIANT" --seed "$SEED" --target-tokens "${TARGET:-180000}" --mix $MIX \
      --micro-batch "${MICRO_BATCH:-1}" --accum-steps "${ACCUM_STEPS:-3}" \
      --eval-windows "${EVAL_WINDOWS:-8}" "${flags[@]}" "$@"
    ;;
  eval)
    python -m scripts.compare_loops --config "$RUN/config.json" --checkpoint "$RUN/pretrain.pt" \
      --input "$DATA"/*-prepared/manifest.json \
      --output "$RUN/eval.json" "$@"
    ;;
  reasoning-data)
    python -m scripts.build_reasoning_sft --output "$REASONING" --seed "$SEED" \
      --train "${REASONING_EXAMPLES:-3000}" --holdout "${REASONING_HOLDOUT:-64}" "$@"
    ;;
  sft-reasoning|grpo)
    if [[ -e "$RUN/$stage.pt" || -e "$RUN/$stage-log.jsonl" ]]; then
      echo "Existing output for $stage in $RUN" >&2; exit 1
    fi
    common=(--config "$RUN/config.json" --seed "$SEED"
      --validation "$REASONING/validation.jsonl" --output "$RUN/$stage.pt" --log-file "$RUN/$stage-log.jsonl")
    if [[ "$stage" == sft-reasoning ]]; then
      # Replay general chat: traces alone raised chat NLL from 4.8 to 8.4 in the 21.8M pilot.
      cat "$REASONING/train.jsonl" "$CHAT_DATA/sft.jsonl" > "$REASONING/sft-mix.jsonl"
      python -m scripts.sft "${common[@]}" --data "$REASONING/sft-mix.jsonl" --pretrained "$RUN/sft.pt" --full-context-only \
        --micro-batch "${POST_BATCH:-1}" --accum-steps "${POST_ACCUM:-3}" --steps "${TRACE_STEPS:-500}" \
        --eval-every "${POST_EVAL:-100}" --save-every "${POST_SAVE:-300}" "$@"
    else
      python -m scripts.grpo "${common[@]}" --data "$REASONING/train.jsonl" --sft "$RUN/sft-reasoning.pt" --steps "${GRPO_STEPS:-100}" \
        --group-size "${GRPO_GROUP:-8}" --max-new-tokens "${GRPO_TOKENS:-128}" \
        --eval-every "${GRPO_EVAL:-50}" --val-groups "${GRPO_VAL:-4}" --save-every "${GRPO_SAVE:-50}" "$@"
    fi
    ;;
  eval-stages)
    checkpoints=(--checkpoint base "$RUN/pretrain.pt" --checkpoint sft "$RUN/sft.pt")
    for name in sft-reasoning dpo grpo; do
      if [[ -f "$RUN/$name.pt" ]]; then checkpoints+=(--checkpoint "$name" "$RUN/$name.pt"); fi
    done
    python -m scripts.eval_stages --config "$RUN/config.json" "${checkpoints[@]}" --seed "$SEED" \
      --output "${EVAL_OUTPUT:-$RUN/stages}" --max-new-tokens "${EVAL_TOKENS:-128}" "$@"
    ;;
  sft|dpo)
    python -m scripts.prepare_spanish "$CHAT_DATA" --verify-chat "$stage"
    if [[ -e "$RUN/$stage.pt" || -e "$RUN/$stage-log.jsonl" ]]; then
      echo "Existing output for $stage in $RUN" >&2; exit 1
    fi
    if [[ "$stage" == sft ]]; then
      source=(--pretrained "$RUN/pretrain.pt")
    else
      source=(--sft "${DPO_SFT:-$RUN/sft.pt}" --lr-adamw "${DPO_LR:-5e-6}" --warmup-steps "${DPO_WARMUP:-10}")
    fi
    python -m "scripts.$stage" --config "$RUN/config.json" "${source[@]}" --data "$CHAT_DATA/$stage.jsonl" \
      --output "$RUN/$stage.pt" --log-file "$RUN/$stage-log.jsonl" --seed "$SEED" \
      --val-fraction "${VAL_FRACTION:-0.1}" --micro-batch "${POST_BATCH:-1}" --accum-steps "${POST_ACCUM:-3}" \
      --eval-every "${POST_EVAL:-100}" --save-every "${POST_SAVE:-300}" --full-context-only "$@"
    ;;
  help|-h|--help)
    echo "Stages: tokenizer | web|wiki|edu|books|en|sft-data|dpo-data [--download] | prepare | plan | train [--resume] | eval | sft | reasoning-data | sft-reasoning | dpo | grpo | eval-stages"
    echo "See docs/RONDO_ES.md. DATA=$DATA CONFIG=$CONFIG VARIANT=$VARIANT MIX=\"$MIX\" RUN=$RUN"
    ;;
  *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
