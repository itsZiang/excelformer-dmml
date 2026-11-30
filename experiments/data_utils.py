"""Dataset loading, preprocessing and metrics, as in ExcelFormer/run_default_config_excel.py."""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.special
import torch
from category_encoders import CatBoostEncoder
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.metrics import roc_auc_score

import config

if str(config.EXCELFORMER_DIR) not in sys.path:
    sys.path.insert(0, str(config.EXCELFORMER_DIR))
from lib.data import Dataset, Transformations, prepare_tensors, transform_dataset  # noqa: E402


@dataclass
class PreparedData:
    name: str
    dataset: Dataset                 # targets standardized for regression (y_info has mean/std)
    X: dict[str, torch.Tensor]       # train/val/test, features sorted by mutual information (desc.)
    y: dict[str, torch.Tensor]
    mi_weights: torch.Tensor         # normalized MI of the sorted features (Feat-Mix lambdas)
    n_features_for_batch: int
    benchmark_y_std: float | None    # std of the original regression target (info.json)

    @property
    def d_out(self) -> int:
        return self.dataset.n_classes or 1

    @property
    def metric_name(self) -> str:
        if self.dataset.is_binclass:
            return "roc_auc"
        return "accuracy" if self.dataset.is_multiclass else "neg_rmse"


def dataset_dir(group: str, name: str) -> Path:
    return config.ARTIFACTS_DIR / group / name


def read_info(group: str, name: str) -> dict:
    return json.loads((dataset_dir(group, name) / "info.json").read_text(encoding="utf-8"))


def _mutual_information(dataset: Dataset, cache_path: Path) -> np.ndarray:
    """MI of each feature with the target; computed once per dataset and cached (as the authors do)."""
    n_features = dataset.X_num["train"].shape[1]
    try:
        scores = np.load(cache_path)
        if scores.shape == (n_features,):
            return scores
    except (OSError, ValueError):
        pass
    mi_function = mutual_info_regression if dataset.is_regression else mutual_info_classif
    scores = mi_function(dataset.X_num["train"], dataset.y["train"], random_state=config.MI_RANDOM_STATE)
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_name(f"{cache_path.stem}.{os.getpid()}.tmp.npy")
        np.save(tmp_path, scores)
        os.replace(tmp_path, cache_path)  # atomic, parallel workers never read half a file
    except OSError:
        pass
    return scores


CAT_ENCODINGS = ("catboost", "catboost_oof")


def encode_categorical(X_cat: dict[str, np.ndarray], y_train: np.ndarray, classification: bool,
                       encoding: str = "catboost", n_folds: int = 5, seed: int = 0) -> dict[str, np.ndarray]:
    """Categorical features -> CatBoostEncoder target statistics.

    "catboost" (the authors' code): fit on train, then transform every split without y, so each
    training row is encoded with target statistics that include its own label (target leakage).
    "catboost_oof": val / test exactly as above, but every training row is encoded by an encoder fit on
    the other n_folds - 1 folds (cross-fitting, as sklearn's TargetEncoder.fit_transform does), so a
    training row never sees its own label."""
    if encoding not in CAT_ENCODINGS:
        raise ValueError(f"cat encoding must be one of {CAT_ENCODINGS}, got {encoding!r}")
    cols = list(range(X_cat["train"].shape[1]))
    encoder = CatBoostEncoder(cols=cols, return_df=False).fit(X_cat["train"], y_train)
    encoded = {split: encoder.transform(X_cat[split]).astype(np.float32) for split in X_cat}
    if encoding == "catboost_oof":
        from sklearn.model_selection import KFold, StratifiedKFold
        splitter = (StratifiedKFold if classification else KFold)(n_folds, shuffle=True, random_state=seed)
        oof = np.empty_like(encoded["train"])
        for fit_ids, held_out in splitter.split(X_cat["train"], y_train):
            fold_encoder = CatBoostEncoder(cols=cols, return_df=False).fit(X_cat["train"][fit_ids], y_train[fit_ids])
            oof[held_out] = fold_encoder.transform(X_cat["train"][held_out]).astype(np.float32)
        encoded["train"] = oof
    return encoded


def load_dataset(group: str, name: str, cat_encoding: str = "catboost") -> PreparedData:
    path = dataset_dir(group, name)
    dataset = transform_dataset(
        Dataset.from_dir(path),
        Transformations(seed=config.TRANSFORM_SEED, normalization=config.NORMALIZATION),
        cache_dir=None,
    )
    if dataset.X_num is None:
        raise ValueError(f"{name}: ExcelFormer needs numerical features")
    dataset.X_num = {split: value.astype(np.float32) for split, value in dataset.X_num.items()}

    # The authors pick the batch size from dataset.n_features after the CatBoost columns were
    # added to X_num but while X_cat is still set, so categorical features count twice.
    n_features_for_batch = dataset.n_features
    has_categorical = dataset.X_cat is not None
    if config.CATBOOST_ENCODE and has_categorical:
        encoded = encode_categorical(dataset.X_cat, dataset.y["train"], not dataset.is_regression, cat_encoding)
        for split in ["train", "val", "test"]:
            dataset.X_num[split] = np.concatenate([encoded[split], dataset.X_num[split]], axis=1)
        n_features_for_batch = dataset.n_features
        dataset.X_cat = None
    elif dataset.X_cat is not None:
        raise ValueError(f"{name}: categorical features need CATBOOST_ENCODE = True")

    X, _, y = prepare_tensors(dataset, device="cpu")

    # the MI (feature order) depends on the encoded values: one cache file per encoding
    suffix = f"__{cat_encoding}" if has_categorical and cat_encoding != "catboost" else ""
    scores = _mutual_information(dataset, config.CACHE_DIR / "mi" / group / f"{name}{suffix}.npy")
    order = np.argsort(-scores)
    X = {split: value[:, order] for split, value in X.items()}
    mi_weights = torch.from_numpy(scores[order] / max(scores.sum(), 1e-12)).float()

    std = (read_info(group, name).get("y_info_from_benchmark") or {}).get("std")
    return PreparedData(
        name=name, dataset=dataset, X=X, y=y, mi_weights=mi_weights,
        n_features_for_batch=n_features_for_batch,
        benchmark_y_std=float(std) if std is not None and dataset.is_regression else None,
    )


def score(data: PreparedData, split: str, prediction: np.ndarray) -> float:
    """Metric of the authors' script (higher is better):
    binclass -> ROC AUC, multiclass -> accuracy, regression -> -RMSE.

    For regression the benchmark files hold targets that are already standardized; the
    authors' value is -RMSE x y_info["std"] in those units, and the paper's tables are in the
    original units, so this also multiplies by the benchmark's std (info.json).
    """
    y_true = data.dataset.y[split]
    if data.dataset.is_binclass:
        return float(roc_auc_score(y_true, scipy.special.expit(prediction)))
    if data.dataset.is_multiclass:
        return float(np.mean(prediction.argmax(axis=1) == y_true))
    rmse = float(np.sqrt(np.mean((y_true.astype(np.float64) - prediction.astype(np.float64)) ** 2)))
    rmse *= data.dataset.y_info["std"]
    if data.benchmark_y_std is not None:
        rmse *= data.benchmark_y_std
    return -rmse
