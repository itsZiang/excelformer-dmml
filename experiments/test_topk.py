"""Checks of topk.py on tiny inputs (CPU, a few seconds):  python experiments/test_topk.py"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import scipy.special

sys.path.insert(0, str(Path(__file__).resolve().parent))
import topk  # noqa: E402


def test_ensemble_predictions() -> None:
    a, b = np.array([0.0, 2.0]), np.array([2.0, -2.0])
    binary = topk.ensemble_predictions([a, b], "binclass")
    assert np.allclose(scipy.special.expit(binary), (scipy.special.expit(a) + scipy.special.expit(b)) / 2)
    assert np.allclose(topk.ensemble_predictions([a, b], "regression"), [1.0, 0.0])
    logits = [np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 3.0, 0.0]])]
    multi = topk.ensemble_predictions(logits, "multiclass")
    expected = (scipy.special.softmax(logits[0], -1) + scipy.special.softmax(logits[1], -1)) / 2
    assert np.allclose(np.exp(multi), expected)


def test_topk_keeps_best() -> None:
    top = topk.TopK(2)
    for epoch, val in enumerate([0.5, 0.9, 0.7, 0.9, 0.1], 1):
        top.add(val, epoch, np.array([float(epoch)]), np.array([float(epoch)]))
    assert [item[1] for item in top.items] == [2, 4]  # best two; on ties the earlier epoch first


def test_top1_is_the_best_epoch() -> None:
    top = topk.TopK(1)
    for epoch, val in enumerate([0.2, 0.8, 0.5], 1):
        top.add(val, epoch, np.array([float(epoch)]), np.array([float(epoch)]))
    prediction = topk.ensemble_predictions([item[3] for item in top.items], "regression")
    assert top.items[0][1] == 2 and np.allclose(prediction, [2.0])  # k = 1 is the paper's selection


if __name__ == "__main__":
    tests = [value for name, value in dict(globals()).items() if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"all {len(tests)} checks passed")
