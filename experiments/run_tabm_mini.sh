#!/usr/bin/env bash
# Bước 2: Chạy ExcelFormer + TabM-mini (ICLR 2025) trên 32 bộ dữ liệu small,
#         sau đó tự động xuất bảng tổng hợp mức cải thiện so với baseline.
# Cách chạy:  bash experiments/run_tabm_mini.sh
set -euo pipefail

GROUP="small"
MIX_TYPES="feat_mix hidden_mix none"
SEEDS="42 20 31 53 64"
K=32
ADAPTER_INIT="normal"
MAX_EPOCHS=500
PATIENCE=32
WORKERS="auto"
BASELINE_RESULTS="results/baseline"
RESULTS="results/tabm_mini"

cd "$(dirname "$0")"
PYTHON="${PYTHON:-$( [ -x ../.venv/bin/python ] && echo ../.venv/bin/python || echo python )}"

"$PYTHON" train_tabm_mini.py \
    --group "$GROUP" \
    --mix-types $MIX_TYPES \
    --seeds $SEEDS \
    --k "$K" \
    --adapter-init "$ADAPTER_INIT" \
    --max-epochs "$MAX_EPOCHS" \
    --patience "$PATIENCE" \
    --workers "$WORKERS" \
    --results "$RESULTS" \
    --baseline-results "$BASELINE_RESULTS" \
    "$@"
