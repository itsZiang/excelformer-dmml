#!/usr/bin/env bash
# ExcelFormer gốc vs ExcelFormer + TabM-mini (ICLR 2025) trên 32 bộ small, chỉ một lệnh:
#     bash experiments/run_tabm.sh
# Bước 1 train ExcelFormer gốc, bước 2 train TabM-mini, bước 3 xuất bảng so sánh + kiểm định
# thống kê vào results/tabm_mini/summary_vs_baseline.md. Bị ngắt thì chạy lại đúng lệnh này:
# run nào đã xong sẽ được bỏ qua.
# Flag thêm sau lệnh được truyền cho cả hai bước (vd. --datasets A B --seeds 42 --max-epochs 3);
# đổi thư mục kết quả hay k thì dùng biến môi trường: RESULTS=/tmp/x K=4 bash experiments/run_tabm.sh

MIX_TYPES="hidden_mix"      # Hid-Mix như cấu hình mặc định của paper; thêm "feat_mix none" nếu muốn (lâu gấp 3)
SEEDS="42 20 31 53 64"
K="${K:-32}"                # số thành viên ensemble của TabM-mini
MAX_EPOCHS=500
PATIENCE=32
WORKERS="auto"              # số run train cùng lúc trên GPU
RESULTS="${RESULTS:-results}"  # thư mục kết quả, tính từ experiments/ (baseline/ và tabm_mini/ nằm trong đó)

set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-$( [ -x ../.venv/bin/python ] && echo ../.venv/bin/python || echo python )}"
COMMON=(--group small --mix-types $MIX_TYPES --seeds $SEEDS
        --max-epochs "$MAX_EPOCHS" --patience "$PATIENCE" --workers "$WORKERS")

echo "=== 1/2  ExcelFormer gốc ==="
"$PYTHON" train.py "${COMMON[@]}" --results "$RESULTS/baseline" --no-evaluate "$@"

echo "=== 2/2  ExcelFormer + TabM-mini (k=$K), rồi so sánh với ExcelFormer gốc ==="
"$PYTHON" train_tabm_mini.py "${COMMON[@]}" --k "$K" \
    --results "$RESULTS/tabm_mini" --baseline-results "$RESULTS/baseline" "$@"
