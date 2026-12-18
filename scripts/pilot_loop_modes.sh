#!/usr/bin/env bash
# Pilot 21.8M: add vs message vs attnres, fixed 3 passes, 1.2M tokens, seeds 0-2.
set -euo pipefail
cd /path/to/rondo-llm
source /home/user/venvs/rondo-torch29/bin/activate
export TRITON_F32_DEFAULT=ieee HF_HOME=$PWD/data/hf-home HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
mkdir -p runs/loop-modes
for seed in 0 1 2; do
  for mode in add message attnres; do
    out=runs/loop-modes/$mode-s$seed
    [ -e "$out/pretrain.pt" ] && continue
    rm -rf "$out"
    start=$(date +%s)
    python -m scripts.train_spanish --config configs/pilot-loop-modes/pilot-$mode.json --data data/rondo-es-pilot \
      --output "$out" --variant x3 --seed $seed --target-tokens 1200000 --micro-batch 4 --accum-steps 2 \
      --eval-windows 32 --mix web=80 wiki=20 --train > "$out.log" 2>&1
    echo "DONE $mode s$seed $(( $(date +%s) - start ))s"
  done
done
echo ALL_DONE
