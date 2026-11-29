from __future__ import annotations

import gc
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from category_encoders import CatBoostEncoder
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
EXCELFORMER_DIR = ROOT / "ExcelFormer"
if str(EXCELFORMER_DIR) not in sys.path:
    sys.path.insert(0, str(EXCELFORMER_DIR))

from bin import ExcelFormer
from lib.data import Dataset, Transformations, prepare_tensors, transform_dataset

PAPER_SEEDS = [42, 20, 31, 53, 64]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _save_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def _batch_sizes(n_features: int, dataset_name: str) -> tuple[int, int]:
    paper_sizes = {
        "churn": 128,
        "eye": 128,
        "gesture": 128,
        "california": 256,
        "house": 256,
        "higgs-small": 512,
        "helena": 512,
        "jannis": 512,
        "covtype": 1024,
    }
    if dataset_name in paper_sizes:
        return paper_sizes[dataset_name], 512
    if n_features <= 32:
        return 512, 8192
    if n_features <= 100:
        return 128, 512
    if n_features <= 1000:
        return 32, 64
    return 16, 16


def _prepare_dataset(dataset_dir: Path, seed: int) -> tuple[Dataset, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    dataset = transform_dataset(
        Dataset.from_dir(dataset_dir),
        Transformations(seed=seed, normalization="quantile"),
        cache_dir=None,
    )
    if dataset.X_num is None:
        raise ValueError("ExcelFormer requires numerical features")

    dataset.X_num = {key: value.astype(np.float32) for key, value in dataset.X_num.items()}
    if dataset.X_cat is not None:
        cardinalities = dataset.get_category_sizes("train")
        encoder = CatBoostEncoder(
            cols=list(range(len(cardinalities))),
            return_df=False,
        ).fit(dataset.X_cat["train"], dataset.y["train"])
        for split in ["train", "val", "test"]:
            encoded = encoder.transform(dataset.X_cat[split]).astype(np.float32)
            dataset.X_num[split] = np.concatenate([encoded, dataset.X_num[split]], axis=1)
        dataset.X_cat = None

    X_num, _, ys = prepare_tensors(dataset, device="cpu")
    if X_num is None:
        raise ValueError("No numerical tensors available after preprocessing")
    return dataset, X_num, ys


def _order_features(dataset: Dataset, X_num: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    mi_function = mutual_info_regression if dataset.is_regression else mutual_info_classif
    scores = mi_function(dataset.X_num["train"], dataset.y["train"])
    ranks = np.argsort(-scores)
    ordered = {split: value[:, ranks] for split, value in X_num.items()}
    weights = torch.from_numpy(scores[ranks] / max(scores.sum(), 1e-12)).float()
    return ordered, weights


def train_one_seed(
    dataset_name: str,
    dataset_dir: Path,
    result_dir: Path,
    seed: int,
    mix_type: str = "hidden_mix",
    beta: float = 0.5,
    max_epochs: int = 500,
    patience: int = 32,
) -> dict[str, Any]:
    model = optimizer = None
    try:
        seed_everything(seed)
        dataset, X_num, ys = _prepare_dataset(dataset_dir, seed)
        X_num, mi_scores_cpu = _order_features(dataset, X_num)
        mi_scores = mi_scores_cpu.to(DEVICE)
        batch_size, eval_batch_size = _batch_sizes(dataset.n_features, dataset_name)
        loaders = {
            split: DataLoader(
                TensorDataset(X_num[split], ys[split]),
                batch_size=batch_size if split == "train" else eval_batch_size,
                shuffle=split == "train",
                pin_memory=torch.cuda.is_available(),
            )
            for split in ["train", "val", "test"]
        }

        model = ExcelFormer(
            d_numerical=X_num["train"].shape[1],
            d_out=dataset.n_classes or 1,
            categories=None,
            prenormalization=True,
            kv_compression=None,
            kv_compression_sharing=None,
            token_bias=True,
            ffn_dropout=0.0,
            attention_dropout=0.3,
            residual_dropout=0.0,
            n_layers=3,
            n_heads=32,
            d_token=256,
            init_scale=0.01,
        ).to(DEVICE)
        optimizer = AdamW(model.parameters(), lr=1e-4, weight_decay=0.0)
        loss_fn = (
            F.mse_loss if dataset.is_regression
            else F.cross_entropy if dataset.is_multiclass
            else F.binary_cross_entropy_with_logits
        )
        metric_name = "score" if not dataset.is_binclass else "roc_auc"

        def evaluate(split: str) -> dict[str, Any]:
            model.eval()
            predictions = []
            with torch.inference_mode():
                for x_batch, _ in loaders[split]:
                    predictions.append(model(x_batch.to(DEVICE, non_blocking=True), None))
            prediction_array = torch.cat(predictions).cpu().numpy()
            prediction_type = None if dataset.is_regression else "logits"
            return dataset.calculate_metrics({split: prediction_array}, prediction_type)[split]

        best_score = -np.inf
        best_test_score = -np.inf
        final_test_score = -np.inf
        no_improvement = 0
        history = []
        start_time = time.time()

        epoch_progress = tqdm(range(1, max_epochs + 1), desc=f"{dataset_name} seed {seed}", unit="epoch")
        for epoch in epoch_progress:
            model.train()
            epoch_losses = []
            for x_batch_cpu, y_batch_cpu in loaders["train"]:
                x_batch = x_batch_cpu.to(DEVICE, non_blocking=True)
                y_batch = y_batch_cpu.to(DEVICE, non_blocking=True)
                optimizer.zero_grad()
                if mix_type == "none":
                    predictions = model(x_batch, None)
                    loss = loss_fn(predictions, y_batch)
                else:
                    predictions, feature_masks, shuffled_ids = model(
                        x_batch, None, mixup=True, beta=beta, mtype=mix_type
                    )
                    shuffled_ids = torch.as_tensor(shuffled_ids, device=DEVICE)
                    lambdas = (mi_scores * feature_masks).sum(1) if mix_type == "feat_mix" else feature_masks
                    shuffled_targets = y_batch[shuffled_ids]
                    if dataset.is_regression:
                        loss = loss_fn(predictions, lambdas * y_batch + (1 - lambdas) * shuffled_targets)
                    else:
                        loss = (
                            lambdas * loss_fn(predictions, y_batch, reduction="none")
                            + (1 - lambdas) * loss_fn(predictions, shuffled_targets, reduction="none")
                        ).mean()
                loss.backward()
                optimizer.step()
                epoch_losses.append(float(loss.detach().cpu()))

            val_score = float(evaluate("val")[metric_name])
            test_score = float(evaluate("test")[metric_name])
            epoch_loss = float(np.mean(epoch_losses))
            history.append({"epoch": epoch, "loss": epoch_loss, "val": val_score, "test": test_score})
            epoch_progress.set_postfix(loss=f"{epoch_loss:.4f}", val=f"{val_score:.5f}", test=f"{test_score:.5f}")
            if val_score > best_score:
                best_score = val_score
                final_test_score = test_score
                no_improvement = 0
            else:
                no_improvement += 1
            best_test_score = max(best_test_score, test_score)
            if no_improvement >= patience:
                break
        epoch_progress.close()

        result = {
            "status": "success",
            "dataset": dataset_name,
            "seed": seed,
            "mix_type": mix_type,
            "best_validation_score": best_score,
            "test_score_at_best_validation": final_test_score,
            "best_test_score_during_training": best_test_score,
            "epochs": len(history),
            "seconds": time.time() - start_time,
            "history": history,
        }
    except Exception as error:
        result = {
            "status": "failed",
            "dataset": dataset_name,
            "seed": seed,
            "mix_type": mix_type,
            "error_type": type(error).__name__,
            "error": str(error),
        }
    finally:
        if model is not None:
            del model
        if optimizer is not None:
            del optimizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

    _save_json(result_dir / f"seed_{seed}.json", result)
    return result


def run_group(
    group: str,
    seeds: list[int] | None = None,
    mix_type: str = "hidden_mix",
    beta: float = 0.5,
    max_epochs: int = 500,
    patience: int = 32,
) -> list[dict[str, Any]]:
    seeds = PAPER_SEEDS if seeds is None else seeds
    artifact_root = ROOT / "experiments" / "artifacts" / group
    result_root = ROOT / "experiments" / "results" / group
    dataset_dirs = sorted(path for path in artifact_root.iterdir() if path.is_dir())
    results = []
    for dataset_dir in tqdm(dataset_dirs, desc=f"{group} datasets", unit="dataset"):
        dataset_name = dataset_dir.name
        result_dir = result_root / dataset_name
        for seed in seeds:
            result_path = result_dir / f"seed_{seed}.json"
            if result_path.exists():
                results.append(json.loads(result_path.read_text(encoding="utf-8")))
                continue
            results.append(train_one_seed(dataset_name, dataset_dir, result_dir, seed, mix_type, beta, max_epochs, patience))
    return results
