"""ExcelFormer + TabM-mini (Parameter-Efficient Ensembling, Gorishniy et al., ICLR 2025).

Integrates TabM-mini into ExcelFormer (Chen, Yan et al., KDD 2024):
- Shared GLU Tokenizer and shared L-layer SPA + IAI + Tanh-GLU backbone.
- One lightweight multiplicative adapter ``minimal_ensemble_adapter`` of shape
  ``(k, n_tokens, d_token)`` applied right after tokenization (and shared-batch mixup),
  initialized from ``N(0, 1)`` per feature chunk (matching ``TabM.make`` when preceded
  by feature embeddings).
- ``k`` independent ensemble output projections (``LinearEnsemble`` for ``last_fc`` and
  ``head``), trained under the mean of ``k`` independent per-member losses and evaluated by
  averaging probabilities (classification) or predictions (regression).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch import Tensor

_EXPERIMENTS_DIR = Path(__file__).resolve().parent
if str(_EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(_EXPERIMENTS_DIR))

import data_utils  # noqa: E402  (puts ExcelFormer/ on sys.path)
import lib  # noqa: E402
from bin.excel_former import ExcelFormer  # noqa: E402

ScalingInit = Literal["normal", "random-signs"]


def _init_rsqrt_uniform_(tensor: Tensor, d: int) -> Tensor:
    assert d > 0
    bound = d ** -0.5
    return nn.init.uniform_(tensor, -bound, bound)


@torch.inference_mode()
def _init_random_signs_(tensor: Tensor) -> Tensor:
    return tensor.bernoulli_(0.5).mul_(2).add_(-1)


def init_scaling_(
    weight: Tensor,
    distribution: ScalingInit,
    chunks: list[int] | None = None,
) -> Tensor:
    """Initialize multiplicative scaling adapter, optionally sharing one draw per feature chunk."""
    if distribution == "normal":
        init_fn = nn.init.normal_
    elif distribution == "random-signs":
        init_fn = _init_random_signs_
    else:
        raise ValueError(f"Unknown adapter_init: {distribution!r}")

    if chunks is None:
        return init_fn(weight)

    flat = weight.reshape(weight.shape[0], -1) if weight.ndim > 2 else weight
    if flat.ndim != 2:
        raise ValueError(f"Expected weight with >=2 dims, got shape {tuple(weight.shape)}")
    if sum(chunks) != flat.shape[1]:
        raise ValueError(f"sum(chunks)={sum(chunks)} != flat.shape[1]={flat.shape[1]}")

    with torch.inference_mode():
        offset = 0
        for size in chunks:
            draw = torch.empty((flat.shape[0], 1), dtype=flat.dtype, device=flat.device)
            init_fn(draw)
            flat[:, offset:offset + size].copy_(draw.expand(flat.shape[0], size))
            offset += size
    return weight


class LinearEnsemble(nn.Module):
    """``k`` independent linear layers applied in parallel to ``(B, k, in_features)``."""

    def __init__(self, in_features: int, out_features: int, k: int, bias: bool = True) -> None:
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.k = k
        self.weight = nn.Parameter(torch.empty(k, in_features, out_features))
        self.bias = nn.Parameter(torch.empty(k, out_features)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        _init_rsqrt_uniform_(self.weight, self.in_features)
        if self.bias is not None:
            _init_rsqrt_uniform_(self.bias, self.in_features)

    def forward(self, x: Tensor) -> Tensor:
        # x: (B, k, in_features) -> (B, k, out_features)
        out = x.transpose(0, 1).bmm(self.weight).transpose(0, 1)
        if self.bias is not None:
            out = out + self.bias
        return out


class ExcelFormerTabMMini(ExcelFormer):
    """ExcelFormer augmented with a TabM-mini multiplicative adapter and ``k`` output heads."""

    def __init__(
        self,
        *,
        k: int = 32,
        adapter_init: ScalingInit = "normal",
        adapter_chunks: bool = True,
        **kwargs,
    ) -> None:
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        super().__init__(**kwargs)

        categories = kwargs.get("categories")
        n_tokens = kwargs["d_numerical"] + (len(categories) if categories is not None else 0)
        d_token = kwargs["d_token"]
        d_out = kwargs["d_out"]

        self.k = k
        self.adapter_init = adapter_init
        self.adapter_chunks = adapter_chunks

        self.minimal_ensemble_adapter = nn.Parameter(torch.empty(k, n_tokens, d_token))
        chunks = [d_token] * n_tokens if adapter_chunks else None
        init_scaling_(self.minimal_ensemble_adapter, adapter_init, chunks=chunks)

        # Replace single-member prediction head with k independent heads (TabM-mini).
        self.last_fc = LinearEnsemble(n_tokens, 1, k=k, bias=True)
        self.head = LinearEnsemble(d_token, d_out, k=k, bias=True)

    def forward(
        self,
        x_num: Tensor,
        x_cat: Tensor | None = None,
        mixup: bool = False,
        beta: float = 0.5,
        mtype: str = "feat_mix",
    ) -> Tensor | tuple[Tensor, Tensor | float, Tensor]:
        assert x_cat is None
        if mixup and mtype == "niave_mix":
            x_num, feat_masks, shuffled_ids = lib.mixup_data(x_num, beta=beta)

        x = self.tokenizer(x_num)  # (B, f, d)
        if mixup and mtype != "niave_mix":
            mixup_func = {
                "feat_mix": lib.batch_feat_shuffle,
                "hidden_mix": lib.batch_dim_shuffle,
            }[mtype]
            x, feat_masks, shuffled_ids = mixup_func(x, beta=beta)

        batch_size, n_tokens, d_token = x.shape
        # TabM-mini view + element-wise scaling across k members: (B, k, f, d) -> (B*k, f, d).
        x = (x[:, None, :, :] * self.minimal_ensemble_adapter).reshape(
            batch_size * self.k, n_tokens, d_token
        )

        for layer in self.layers:
            x_residual = self._start_residual(x, layer, 0)
            x_residual = layer["attention"](
                x_residual,
                x_residual,
                *self._get_kv_compressions(layer),
            )
            x = self._end_residual(x, x_residual, layer, 0)

            x_residual = self._start_residual(x, layer, 1)
            x_residual = layer["linear0"](x_residual)
            x_residual = self.activation(x_residual)
            x = self._end_residual(x, x_residual, layer, 1)

        # Restore ensemble axis: (B*k, f, d) -> (B, k, f, d)
        x = x.reshape(batch_size, self.k, n_tokens, d_token)

        # Ensemble Linear_f along feature axis f -> 1: (B, k, d)
        x_t = x.permute(1, 0, 3, 2).reshape(self.k, batch_size * d_token, n_tokens)
        x = torch.bmm(x_t, self.last_fc.weight).reshape(self.k, batch_size, d_token).transpose(0, 1)
        if self.last_fc.bias is not None:
            x = x + self.last_fc.bias

        if self.last_normalization is not None:
            x = self.last_normalization(x)
        x = self.last_activation(x.reshape(batch_size * self.k, d_token)).reshape(
            batch_size, self.k, d_token
        )
        x = self.head(x)  # (B, k, d_out)
        if x.shape[-1] == 1:
            x = x.squeeze(-1)  # (B, k)

        if mixup:
            return x, feat_masks, shuffled_ids
        return x


def ensemble_loss(
    prediction: Tensor,
    y: Tensor,
    *,
    is_regression: bool,
    is_multiclass: bool,
    mix_type: str = "none",
    lam: Tensor | float | None = None,
    y_shuffled: Tensor | None = None,
) -> Tensor:
    """Mean of the ``k`` independent per-member losses (TabM ICLR 2025, Sec. 3.1)."""
    batch_size, k = prediction.shape[0], prediction.shape[1]

    def _per_item_loss(pred: Tensor, target: Tensor) -> Tensor:
        if is_regression:
            return (pred - target[:, None]) ** 2
        if is_multiclass:
            target_exp = target[:, None].expand(batch_size, k).reshape(batch_size * k)
            return F.cross_entropy(
                pred.reshape(batch_size * k, -1), target_exp, reduction="none"
            ).reshape(batch_size, k)
        return F.binary_cross_entropy_with_logits(
            pred, target[:, None].expand(batch_size, k), reduction="none"
        )

    if mix_type == "none":
        return _per_item_loss(prediction, y).mean()

    if lam is None or y_shuffled is None:
        raise ValueError("lam and y_shuffled are required when mix_type != 'none'")

    if is_regression:
        y_mix = lam * y + (1.0 - lam) * y_shuffled
        return _per_item_loss(prediction, y_mix).mean()

    lam_col = lam[:, None] if isinstance(lam, Tensor) else lam
    loss_a = _per_item_loss(prediction, y)
    loss_b = _per_item_loss(prediction, y_shuffled)
    return (lam_col * loss_a + (1.0 - lam_col) * loss_b).mean()


def ensemble_score(data: data_utils.PreparedData, split: str, prediction: Tensor) -> float:
    """Evaluate ensemble predictions by averaging probabilities (clf) or predictions (reg)."""
    y_true = data.dataset.y[split]
    if data.dataset.is_binclass:
        mean_prob = torch.sigmoid(prediction.double()).mean(dim=1).cpu().numpy()
        return float(roc_auc_score(y_true, mean_prob))
    if data.dataset.is_multiclass:
        mean_prob = torch.softmax(prediction.double(), dim=-1).mean(dim=1).cpu().numpy()
        return float(np.mean(mean_prob.argmax(axis=1) == y_true))

    mean_pred = prediction.double().mean(dim=1).cpu().numpy()
    rmse = float(np.sqrt(np.mean((y_true.astype(np.float64) - mean_pred) ** 2)))
    rmse *= data.dataset.y_info["std"]
    if data.benchmark_y_std is not None:
        rmse *= data.benchmark_y_std
    return -rmse
