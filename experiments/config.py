"""Experiment settings: the paper's default ExcelFormer configuration, in one place.

Every value follows the paper (excelformer.pdf, Sec. 6.1) and the authors' script
ExcelFormer/run_default_config_excel.py (+ run_experiment/excel-former/run_default_config.sh).
Where the two disagree, the paper wins and the authors' value is noted.
"""
from __future__ import annotations

import os
from pathlib import Path

EXPERIMENTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENTS_DIR.parent
EXCELFORMER_DIR = PROJECT_ROOT / "ExcelFormer"  # the authors' code (bin/, lib/)

# Folders; environment variables override them (e.g. on Kaggle, where /kaggle/input is read-only).
ARTIFACTS_DIR = Path(os.environ.get("EXCELFORMER_ARTIFACTS") or EXPERIMENTS_DIR / "artifacts")
RESULTS_DIR = Path(os.environ.get("EXCELFORMER_RESULTS") or EXPERIMENTS_DIR / "results")
CACHE_DIR = Path(os.environ.get("EXCELFORMER_CACHE") or EXPERIMENTS_DIR / "cache")
PAPER_RESULTS_DIR = EXPERIMENTS_DIR / "paper_results"


def set_dirs(artifacts: str | Path | None = None, results: str | Path | None = None,
             cache: str | Path | None = None) -> None:
    """Override the folders here and in the environment (inherited by worker processes)."""
    global ARTIFACTS_DIR, RESULTS_DIR, CACHE_DIR
    for env_name, value in [("EXCELFORMER_ARTIFACTS", artifacts), ("EXCELFORMER_RESULTS", results),
                            ("EXCELFORMER_CACHE", cache)]:
        if value:
            os.environ[env_name] = str(Path(value).expanduser().resolve())
    ARTIFACTS_DIR = Path(os.environ.get("EXCELFORMER_ARTIFACTS") or ARTIFACTS_DIR)
    RESULTS_DIR = Path(os.environ.get("EXCELFORMER_RESULTS") or RESULTS_DIR)
    CACHE_DIR = Path(os.environ.get("EXCELFORMER_CACHE") or CACHE_DIR)

# --------------------------------------------------------------------------- datasets
# Folders under artifacts/<group>/ (the authors' benchmark: huggingface.co/datasets/jyansir/excelformer).
# Small datasets are named as in the paper's Table 14.
SMALL_DATASETS = [
    "Absenteeism at work",
    "Climate Model Simulation Crashes",
    "HCV data",
    "Parkinson Dataset",
    "QSAR Bioconcentration classes",
    "Quality Assessment of DC",
    "User Knowledge Modeling",
    "Z-Alizadeh Sani",
    "Real Estate DataSet",
    "Startup Success Prediction",
    "Store Data Performance",
    "The Estonia Disaster Passenger List",
    "chronic kidney disease",
    "AAPL_stock_price_2021_2022_1",
    "ELE-1",
    "Fish-market",
    "HappinessRank_2015",
    "Indian-Liver-Patient-Patient",
    "Intersectional-Bias-Assessment",
    "analcatdata_creditscore",
    "bodyfat",
    "boston_corrected",
    "cps_85_wages",
    "disclosure_z",
    "fruitfly",
    "hungarian",
    "lowbwt",
    "residential_building",
    "rmftsa_ladata",
    "strikes",
    "weather_ankara",
    "yacht_hydrodynamics",
]
LARGE_DATASETS = ["Ailerons", "sulfur", "bank-marketing", "MagicTelescope", "eye"]
GROUPS = {"small": SMALL_DATASETS, "large": LARGE_DATASETS}

# --------------------------------------------------------------------------- runs
SEEDS = [42, 20, 31, 53, 64]           # run_default_config.sh; the paper reports the mean of 5 seeds
MIX_TYPES = ["feat_mix", "hidden_mix", "none"]  # "O. + F (d)", "O. + H (d)" and no augmentation
ALL_MIX_TYPES = ["feat_mix", "hidden_mix", "niave_mix", "none"]  # spelling of the authors' code

# --------------------------------------------------------------------------- preprocessing
NORMALIZATION = "quantile"       # quantile transform of numerical features (FT-Transformer's lib)
TRANSFORM_SEED = 0               # Transformations() default seed, the same for every run seed
CATBOOST_ENCODE = True           # --catenc: categorical -> numerical with CatBoostEncoder
MI_RANDOM_STATE = 0              # mutual-information feature order (authors: unseeded, cached per dataset)

# --------------------------------------------------------------------------- model
MODEL = {
    "prenormalization": True,
    "kv_compression": None,
    "kv_compression_sharing": None,
    "token_bias": True,
    "n_layers": 3,               # L = 3
    "d_token": 256,              # d = 256
    "n_heads": 32,
    "attention_dropout": 0.3,
    "ffn_dropout": 0.0,
    "residual_dropout": 0.0,
    "init_scale": 0.01,          # interaction attenuated initialization
}

# --------------------------------------------------------------------------- training
TRAINING = {
    "optimizer": "adamw",        # AdamW, default betas/eps
    "lr": 1e-4,
    "weight_decay": 0.0,
    "max_epochs": 500,
    "warmup_epochs": 10,         # linear warmup, then CosineAnnealingLR(T_max=max_epochs - warmup), per epoch
    "patience": 32,              # paper; the authors' script defaults to --early_stop 200
    "beta": 0.5,                 # Beta(0.5, 0.5) for Feat-Mix and Hid-Mix
}

# Batch sizes of the authors' script: per dataset (FT-Transformer settings), otherwise by #features.
BATCH_SIZE_BY_DATASET = {
    "churn": 128, "eye": 128, "gesture": 128, "california": 256, "house": 256,
    "higgs-small": 512, "helena": 512, "jannis": 512, "covtype": 1024,
}


def batch_size(dataset_name: str, n_features: int) -> int:
    """Training batch size. n_features is counted like the authors' script does (see data_utils)."""
    if dataset_name in BATCH_SIZE_BY_DATASET:
        return BATCH_SIZE_BY_DATASET[dataset_name]
    if n_features <= 32:
        return 512
    if n_features <= 100:
        return 128
    if n_features <= 1000:
        return 32
    return 16


EVAL_BATCH_SIZE = 4096  # only affects speed, not results

# --------------------------------------------------------------------------- ablation (paper Table 4)
# No data augmentation. Each variant switches the three architectural components on or off:
#   spa: semi-permeable attention (mask over the MI-sorted features) vs. vanilla self-attention
#   iai: interaction-attenuated initialization (init_scale for W_q, W_k, W_v and the first FFN layer)
#        vs. typical Kaiming initialization
#   glu: tanh-GLU attentive module vs. a vanilla Linear -> ReLU -> Linear FFN
# See ablation_model.py; "spa_iai_glu" is the full ExcelFormer.
ABLATION_VARIANTS = {
    "baseline":    {"spa": False, "iai": False, "glu": False},
    "spa":         {"spa": True,  "iai": False, "glu": False},
    "iai":         {"spa": False, "iai": True,  "glu": False},
    "spa_iai":     {"spa": True,  "iai": True,  "glu": False},
    "glu":         {"spa": False, "iai": False, "glu": True},
    "spa_iai_glu": {"spa": True,  "iai": True,  "glu": True},
}
ABLATION_DEFAULT_VARIANTS = ["baseline", "iai", "spa", "spa_iai", "spa_iai_glu"]
# (group, folder name). The 2 large ones plus small ones that are not saturated (AUC < 0.98 in the
# paper), not tiny (>= 150 training rows) and have >= 5 features, so that SPA has something to mask.
ABLATION_DATASETS = [
    ("large", "MagicTelescope"),                   # binary, 10 features
    ("large", "Ailerons"),                         # regression, 33 features
    ("small", "Absenteeism at work"),              # binary, 20 features
    ("small", "Climate Model Simulation Crashes"), # binary, 19
    ("small", "Parkinson Dataset"),                # binary, 46
    ("small", "QSAR Bioconcentration classes"),    # binary, 11
    ("small", "Z-Alizadeh Sani"),                  # binary, 54
    ("small", "Real Estate DataSet"),              # binary, 13
    ("small", "Indian-Liver-Patient-Patient"),     # binary, 11
    ("small", "hungarian"),                        # binary, 13
    ("small", "boston_corrected"),                 # regression, 19
    ("small", "cps_85_wages"),                     # regression, 10
    ("small", "rmftsa_ladata"),                    # regression, 10
    ("small", "strikes"),                          # regression, 6
    ("small", "weather_ankara"),                   # regression, 9
    ("small", "yacht_hydrodynamics"),              # regression, 6
    ("small", "bodyfat"),                          # regression, 14
]
