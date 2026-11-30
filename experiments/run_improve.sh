#!/usr/bin/env bash
# Compare ExcelFormer improvements with the original (ExcelFormer + Hid-Mix, default settings):
# edit the settings below, then run  bash experiments/run_improve.sh

# round 6 (default): sam = sharpness-aware minimization; val_loss_select = pick the epoch by validation
# cross-entropy (from "rerun", a rerun of the original on the 17 classification datasets)
# round 5: ple hl_gauss; round 4: soup_runs uniform_soup greedy_soup; round 3: cat_oof;
# round 2: more_steps hybrid c_mixup; round 1: periodic feat_hid_mix ema topk
CONFIGS="original topk sam sam+topk rerun val_loss_select"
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
