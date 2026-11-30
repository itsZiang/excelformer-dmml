"""Top-k checkpoint ensemble for ExcelFormer.

The paper reports the test score of the single epoch with the best validation score. On the small
datasets the validation set has only 16-160 rows, so that choice is noisy. Instead, keep the val /
test predictions of the k epochs with the best validation score and average them: probabilities for
classification, values for regression. The epochs are chosen on validation only, and nothing else
changes (architecture, hyperparameters, training), so it costs no extra training.
"""
from __future__ import annotations

import numpy as np
import scipy.special

import data_utils


def ensemble_predictions(predictions: list[np.ndarray], task: str) -> np.ndarray:
    """Average several raw model outputs (logits for classification) into one raw output that
    data_utils.score understands: classification averages probabilities, regression values."""
    stacked = np.stack([p.astype(np.float64) for p in predictions])
    if task == "binclass":
        probability = scipy.special.expit(stacked).mean(0)
        return scipy.special.logit(np.clip(probability, 1e-12, 1 - 1e-12))
    if task == "multiclass":
        probability = scipy.special.softmax(stacked, axis=-1).mean(0)
        return np.log(np.clip(probability, 1e-12, None))
    return stacked.mean(0)


class TopK:
    """Keeps the val/test predictions of the k epochs with the best validation score."""

    def __init__(self, k: int) -> None:
        self.k = k
        self.items: list[tuple[float, int, np.ndarray, np.ndarray]] = []  # (val score, epoch, val, test)

    def add(self, val_score: float, epoch: int, val_prediction: np.ndarray, test_prediction: np.ndarray) -> None:
        self.items.append((val_score, epoch, val_prediction, test_prediction))
        self.items.sort(key=lambda item: (-item[0], item[1]))  # best first, earlier epoch on ties
        del self.items[self.k:]

    def scores(self, data: data_utils.PreparedData) -> dict:
        task = ("binclass" if data.dataset.is_binclass else
                "multiclass" if data.dataset.is_multiclass else "regression")
        val = ensemble_predictions([item[2] for item in self.items], task)
        test = ensemble_predictions([item[3] for item in self.items], task)
        return {"topk": self.k, "topk_epochs": [item[1] for item in self.items],
                "val_score_topk_ensemble": data_utils.score(data, "val", val),
                "test_score_topk_ensemble": data_utils.score(data, "test", test)}
