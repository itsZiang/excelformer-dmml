#!/usr/bin/env bash
# Compare ExcelFormer improvements with the original (ExcelFormer + Hid-Mix, default settings):
# edit the settings below, then run  bash experiments/run_improve.sh

# round 2 (default): more_steps hybrid c_mixup, each also scored "+topk" on the same runs (free)
# round 1: periodic feat_hid_mix ema topk combined; after round 2: round2 (more_steps + hybrid + c_mixup + topk)
CONFIGS="original topk more_steps hybrid c_mixup more_steps+topk hybrid+topk c_mixup+topk"
GROUP="small"                     # small | large | all
SEEDS="42 20 31 53 64"
MAX_EPOCHS=500
PATIENCE=32
WORKERS="auto"                    # runs trained at the same time on the GPU
RESULTS="results"                 # output folder, relative to experiments/ (improve/ goes inside)

cd "$(dirname "$0")"
python improve.py \
    --configs $CONFIGS \
    --group $GROUP \
    --seeds $SEEDS \
    --max-epochs $MAX_EPOCHS \
    --patience $PATIENCE \
    --workers $WORKERS \
    --results $RESULTS
