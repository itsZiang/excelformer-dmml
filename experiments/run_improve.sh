#!/usr/bin/env bash
# Compare ExcelFormer improvements with the original (ExcelFormer + Hid-Mix, default settings):
# edit the settings below, then run  bash experiments/run_improve.sh

# round 7 (default): Feat-Mix with GBDT teacher labels (fm_teacher, fm_teacher_res) vs the paper's feat_mix
# round 6: sam val_loss_select; round 5: ple hl_gauss; round 4: soup_runs uniform_soup greedy_soup; round 3: cat_oof;
# round 2: more_steps hybrid c_mixup; round 1: periodic feat_hid_mix ema topk
CONFIGS="original topk feat_mix fm_teacher fm_teacher_res feat_mix+topk fm_teacher+topk fm_teacher_res+topk"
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
