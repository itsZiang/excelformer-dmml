"""Checks of improvements.py on tiny inputs (CPU, a few seconds):  python experiments/test_improvements.py"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import scipy.special
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import improvements  # noqa: E402
from bin import ExcelFormer  # noqa: E402

N_FEATURES, D, BATCH = 5, 8, 4
TINY = {"d_token": D, "n_heads": 2, "n_layers": 2}


def test_glu_model_is_excelformer() -> None:
    torch.manual_seed(0)
    original = ExcelFormer(d_numerical=N_FEATURES, d_out=1, categories=None, **{**config.MODEL, **TINY})
    torch.manual_seed(0)
    ours = improvements.build_model(N_FEATURES, 1, tokenizer="glu", **TINY)
    a, b = original.state_dict(), ours.state_dict()
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_periodic_tokenizer() -> None:
    torch.manual_seed(0)
    model = improvements.build_model(N_FEATURES, 1, tokenizer="periodic", periodic_frequencies=6, **TINY)
    tokenizer = model.tokenizer
    assert isinstance(tokenizer, improvements.PeriodicTokenizer)
    assert tuple(tokenizer.frequencies.shape) == (N_FEATURES, 6)
    assert tuple(tokenizer.weight.shape) == (N_FEATURES, 12, D)
    x = torch.randn(BATCH, N_FEATURES)
    tokens = tokenizer(x)
    assert tuple(tokens.shape) == (BATCH, N_FEATURES, D) and bool((tokens >= 0).all())  # ReLU
    # by hand for feature 2
    v = 2 * np.pi * tokenizer.frequencies[2][None] * x[:, 2:3]
    expected = torch.relu(torch.cat([torch.cos(v), torch.sin(v)], -1) @ tokenizer.weight[2] + tokenizer.bias[2])
    assert torch.allclose(tokens[:, 2], expected, atol=1e-6)
    # token i depends on feature i only
    x2 = x.clone()
    x2[:, 3] += 1.0
    changed = (tokenizer(x2) - tokens).abs().amax(dim=(0, 2)) > 0
    assert changed.tolist() == [False, False, False, True, False]
    # the whole model trains, mixup included (Feat-Mix / Hid-Mix act on the tokens)
    for mtype in ["feat_mix", "hidden_mix"]:
        out, _, _ = model(x, None, mixup=True, beta=0.5, mtype=mtype)
        out.sum().backward()
    assert tokenizer.frequencies.grad is not None and tokenizer.weight.grad is not None


def test_weight_ema() -> None:
    model = torch.nn.Linear(3, 2)
    start = [p.detach().clone() for p in model.parameters()]
    ema = improvements.WeightEMA(model, decay=0.9)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    ema.update(model)  # first update: decay warmed up to min(0.9, 1/10) = 0.1
    for p0, p_ema in zip(start, ema.model.parameters()):
        assert torch.allclose(p_ema, 0.1 * p0 + 0.9 * (p0 + 1.0))
    for _ in range(200):  # later the decay is 0.9: the average converges to the current weights
        ema.update(model)
    assert ema.n_updates == 201
    for p0, p_ema in zip(start, ema.model.parameters()):
        assert torch.allclose(p_ema, p0 + 1.0, atol=1e-5)
    assert all(not p.requires_grad for p in ema.model.parameters())


def test_ensemble_predictions() -> None:
    a, b = np.array([0.0, 2.0]), np.array([2.0, -2.0])
    binary = improvements.ensemble_predictions([a, b], "binclass")
    assert np.allclose(scipy.special.expit(binary), (scipy.special.expit(a) + scipy.special.expit(b)) / 2)
    assert np.allclose(improvements.ensemble_predictions([a, b], "regression"), [1.0, 0.0])
    logits = [np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 3.0, 0.0]])]
    multi = improvements.ensemble_predictions(logits, "multiclass")
    expected = (scipy.special.softmax(logits[0], -1) + scipy.special.softmax(logits[1], -1)) / 2
    assert np.allclose(np.exp(multi), expected)


def test_topk_keeps_best() -> None:
    top = improvements.TopK(2)
    for epoch, val in enumerate([0.5, 0.9, 0.7, 0.9, 0.1], 1):
        top.add(val, epoch, np.array([float(epoch)]), np.array([float(epoch)]))
    assert [item[1] for item in top.items] == [2, 4]  # best two; on ties the earlier epoch first


if __name__ == "__main__":
    tests = [value for name, value in dict(globals()).items() if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"all {len(tests)} checks passed")
