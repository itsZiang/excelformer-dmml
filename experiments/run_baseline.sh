#!/usr/bin/env bash
# Bước 1: Chạy ExcelFormer gốc (baseline) trên 32 bộ dữ liệu small.
# Cách chạy:  bash experiments/run_baseline.sh
set -euo pipefail

GROUP="small"
MIX_TYPES="feat_mix hidden_mix none"
SEEDS="42 20 31 53 64"
MAX_EPOCHS=500
PATIENCE=32
WORKERS="auto"
RESULTS="results/baseline"

cd "$(dirname "$0")"
PYTHON="${PYTHON:-$( [ -x ../.venv/bin/python ] && echo ../.venv/bin/python || echo python )}"

"$PYTHON" train.py \
    --group "$GROUP" \
    --mix-types $MIX_TYPES \
    --seeds $SEEDS \
    --max-epochs "$MAX_EPOCHS" \
    --patience "$PATIENCE" \
    --workers "$WORKERS" \
    --results "$RESULTS" \
    "$@"
