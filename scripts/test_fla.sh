#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1
export TRITON_F32_DEFAULT=ieee
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/rondo-triton-cache}"
if [ -d .venv-linux/headers/usr/include/python3.12 ]; then
    export C_INCLUDE_PATH="$PWD/.venv-linux/headers/usr/include/python3.12:$PWD/.venv-linux/headers/usr/include${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}"
fi
.venv-linux/bin/python -m pytest tests/test_fla_gdn.py tests/test_fla_bf16.py -q -rs
