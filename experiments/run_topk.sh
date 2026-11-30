#!/usr/bin/env bash
# Top-k checkpoint ensemble vs. ExcelFormer: edit the settings below, then run  bash experiments/run_topk.sh
# Trains ExcelFormer + Hid-Mix (every run also records the top-k ensemble), then compares the two.

GROUP="small"                     # small | large
MIX_TYPE="hidden_mix"             # the paper's best untuned setting
SEEDS="42 20 31 53 64"
TOPK=5
MAX_EPOCHS=500
PATIENCE=32
WORKERS="auto"                    # runs trained at the same time on the GPU
RESULTS="results"                 # output folder, relative to experiments/

cd "$(dirname "$0")"
python train.py --group $GROUP --mix-types $MIX_TYPE --seeds $SEEDS --topk $TOPK \
    --max-epochs $MAX_EPOCHS --patience $PATIENCE --workers $WORKERS --results $RESULTS
python compare_topk.py --group $GROUP --mix-type $MIX_TYPE --results $RESULTS
