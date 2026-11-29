#!/usr/bin/env bash
# Train ExcelFormer: edit the settings below, then run  bash experiments/run_train.sh

GROUP="all"                       # small | large | all
MIX_TYPES="feat_mix hidden_mix none"   # none = no data augmentation
SEEDS="42 20 31 53 64"
MAX_EPOCHS=500
PATIENCE=32
WORKERS="auto"                    # runs trained at the same time on the GPU
RESULTS="results"                 # output folder, relative to experiments/

cd "$(dirname "$0")"
python train.py \
    --group $GROUP \
    --mix-types $MIX_TYPES \
    --seeds $SEEDS \
    --max-epochs $MAX_EPOCHS \
    --patience $PATIENCE \
    --workers $WORKERS \
    --results $RESULTS
