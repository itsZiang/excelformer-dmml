#!/usr/bin/env bash
# Confirmation test for round 7 (README, "Kiểm chứng vòng 7"): Feat-Mix with the GBDT teacher residual
# vs the paper's Feat-Mix (and the original Hid-Mix, run automatically) on the 15 small regression
# datasets, with 20 new seeds. 15 x 3 x 20 = 900 runs.  bash experiments/run_confirm.sh
DATASETS="AAPL_stock_price_2021_2022_1 ELE-1 Fish-market HappinessRank_2015 bodyfat boston_corrected cps_85_wages
disclosure_z fruitfly lowbwt residential_building rmftsa_ladata strikes weather_ankara yacht_hydrodynamics"
SEEDS="$(seq 1 20)"
WORKERS="auto"
RESULTS="results/confirm"         # relative to experiments/ (improve/ goes inside)

cd "$(dirname "$0")"
python improve.py \
    --configs feat_mix fm_teacher_res \
    --datasets $DATASETS \
    --seeds $SEEDS \
    --workers $WORKERS \
    --results $RESULTS
python confirm.py $RESULTS
