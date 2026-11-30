#!/usr/bin/env bash
# Ablation of SPA / IAI / GLU (paper Table 4), no data augmentation:
# edit the settings below, then run  bash experiments/run_ablation.sh

GROUP="all"                       # small | large | all: which datasets of config.ABLATION_DATASETS to train
VARIANTS="baseline iai spa spa_iai spa_iai_glu"   # also available: glu (baseline + GLU)
DATASETS=()                       # empty = every dataset of GROUP; e.g. ("boston_corrected" "Absenteeism at work")
SEEDS="42 20 31 53 64"
MAX_EPOCHS=500
PATIENCE=32
WORKERS="auto"                    # runs trained at the same time on the GPU
RESULTS="results"                 # output folder, relative to experiments/ (ablation_v2/ goes inside)

EXTRA=()
if [ ${#DATASETS[@]} -gt 0 ]; then EXTRA=(--datasets "${DATASETS[@]}"); fi

cd "$(dirname "$0")"
python ablation.py \
    "${EXTRA[@]}" \
    --group $GROUP \
    --variants $VARIANTS \
    --seeds $SEEDS \
    --max-epochs $MAX_EPOCHS \
    --patience $PATIENCE \
    --workers $WORKERS \
    --results $RESULTS
