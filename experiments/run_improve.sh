#!/usr/bin/env bash
# Compare ExcelFormer improvements with the original (ExcelFormer + Hid-Mix, default settings):
# edit the settings below, then run  bash experiments/run_improve.sh

# round 5 (default): ple = piecewise-linear encoding (authors' TODO), hl_gauss = HL-Gauss loss (regression)
# round 4: soup_runs uniform_soup greedy_soup; round 3: cat_oof; round 2: more_steps hybrid c_mixup;
# round 1: periodic feat_hid_mix ema topk
CONFIGS="original topk ple hl_gauss ple+topk hl_gauss+topk"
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
