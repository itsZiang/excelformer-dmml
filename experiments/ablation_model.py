"""ExcelFormer with switchable SPA, IAI and GLU, for the additive study of the paper's Table 4.

Paper, Sec. 6.4: "the baseline model employs an ExcelFormer with the vanilla self-attention
module initialized using typical Kaiming initialization, along with a vanilla MLP-based FFN".

    spa  on:  semi-permeable attention, i.e. the authors' causal mask over the features sorted by
              mutual information (feature i attends only to features j <= i)
         off: vanilla self-attention, every feature attends to every feature
    iai  on:  interaction-attenuated initialization: weight variance x 1e-4 (init_scale 0.01) for
              iai_scope "spa":  W_q, W_k, W_v, W_out ("all the parameters in the SPA module",
                                paper Sec. 3.1)
              iai_scope "code": W_q, W_k, W_v and the first feed-forward layer (authors' code)
         off: typical Kaiming uniform initialization (scale 1, the default of nn.Linear)
    glu  on:  tanh-GLU feed-forward: Linear(d, 2d) -> a * tanh(b), and the GLU embedding tokenizer
         off: vanilla FFN: Linear(d, d) -> ReLU -> Linear(d, d), the same 2*d*d weights as the GLU
              ("both the vanilla FFN and GLU employ two fully connection layers ... similar
              computational costs", paper Sec. 3); with linear_tokenizer also a linear tokenizer
              x_i * W_i + b_i instead of the GLU embedding (paper Sec. 3.2: "Here we also use GLU
              to replace it")

Everything else (pre-normalization, last_fc over the tokens, PReLU, head) is the authors'
ExcelFormer. With iai_scope "code", linear_tokenizer False and spa = iai = glu = True this model
is the authors' ExcelFormer, parameter for parameter (checked by test_ablation.py).
"""
from __future__ import annotations

import math
import typing as ty

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as nn_init
from torch import Tensor

import config
import data_utils  # noqa: F401  (puts ExcelFormer/ on sys.path)
from bin import ExcelFormer  # noqa: E402
from bin.excel_former import attenuated_kaiming_uniform_  # noqa: E402

IAI_SCOPES = ("spa", "code")


class LinearTokenizer(nn.Module):
    """x_i -> x_i * W_i + b_i for every feature i (FT-Transformer's tokenizer without [CLS]).
    Initialized like the weight and bias of the authors' GLU tokenizer."""

    def __init__(self, d_numerical: int, d_token: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(d_numerical, d_token))
        self.bias = nn.Parameter(torch.empty(d_numerical, d_token))
        attenuated_kaiming_uniform_(self.weight)
        nn_init.kaiming_uniform_(self.bias, a=math.sqrt(5))

    @property
    def n_tokens(self) -> int:
        return len(self.weight)

    def forward(self, x_num: Tensor) -> Tensor:
        return self.weight[None] * x_num[:, :, None] + self.bias[None]


class AblationExcelFormer(ExcelFormer):
    def __init__(self, *, spa: bool, iai: bool, glu: bool, iai_scope: str = "spa",
                 linear_tokenizer: bool = True, init_scale: float | None = None, **model_kwargs):
        if iai_scope not in IAI_SCOPES:
            raise ValueError(f"iai_scope must be one of {IAI_SCOPES}, got {iai_scope!r}")
        scale = config.MODEL["init_scale"] if init_scale is None else init_scale
        # The parent attenuates W_q, W_k, W_v and linear0 with its init_scale (the authors' code).
        super().__init__(init_scale=scale if (iai and iai_scope == "code") else 1.0, **model_kwargs)
        self.spa, self.iai, self.glu = spa, iai, glu
        self.iai_scope, self.linear_tokenizer = iai_scope, linear_tokenizer
        d = model_kwargs["d_token"]

        if iai and iai_scope == "spa":  # every weight of the attention module
            for layer in self.layers:
                attention = layer["attention"]
                for linear in [attention.W_q, attention.W_k, attention.W_v, attention.W_out]:
                    if linear is not None:
                        attenuated_kaiming_uniform_(linear.weight, scale=scale)
                        nn_init.zeros_(linear.bias)

        if not glu:
            first_scale = scale if (iai and iai_scope == "code") else 1.0
            for layer in self.layers:
                layer["linear0"] = nn.Linear(d, d)
                layer["linear1"] = nn.Linear(d, d)
                attenuated_kaiming_uniform_(layer["linear0"].weight, scale=first_scale)
                attenuated_kaiming_uniform_(layer["linear1"].weight)
                nn_init.zeros_(layer["linear0"].bias)
                nn_init.zeros_(layer["linear1"].bias)
            if linear_tokenizer:
                self.tokenizer = LinearTokenizer(model_kwargs["d_numerical"], d)

    def _attention(self, attention: nn.Module, x: Tensor) -> Tensor:
        """The authors' MultiheadAttention (same parameters), with the SPA mask switchable."""
        batch_size, n_tokens, d = x.shape
        n_heads = attention.n_heads
        d_head = d // n_heads

        def split_heads(t: Tensor) -> Tensor:
            return t.reshape(batch_size, n_tokens, n_heads, d_head).transpose(1, 2)

        out = F.scaled_dot_product_attention(
            split_heads(attention.W_q(x)),
            split_heads(attention.W_k(x)),
            split_heads(attention.W_v(x)),
            dropout_p=attention.dropout_p if self.training else 0.0,
            is_causal=self.spa,
        )
        out = out.transpose(1, 2).reshape(batch_size, n_tokens, d)
        if attention.W_out is not None:
            out = attention.W_out(out)
        return out

    def _feed_forward(self, layer: ty.Dict[str, nn.Module], x: Tensor) -> Tensor:
        if self.glu:
            return self.activation(layer["linear0"](x))  # tanh-GLU (lib.tanglu)
        x = F.relu(layer["linear0"](x))
        if self.ffn_dropout:
            x = F.dropout(x, self.ffn_dropout, self.training)
        return layer["linear1"](x)

    def forward(self, x_num: Tensor, x_cat: ty.Optional[Tensor] = None) -> Tensor:
        assert x_cat is None
        x = self.tokenizer(x_num)
        for layer in self.layers:
            layer = ty.cast(ty.Dict[str, nn.Module], layer)
            x_residual = self._start_residual(x, layer, 0)
            x_residual = self._attention(layer["attention"], x_residual)
            x = self._end_residual(x, x_residual, layer, 0)

            x_residual = self._start_residual(x, layer, 1)
            x_residual = self._feed_forward(layer, x_residual)
            x = self._end_residual(x, x_residual, layer, 1)

        x = self.last_fc(x.transpose(1, 2))[:, :, 0]  # b f d -> b d
        if self.last_normalization is not None:
            x = self.last_normalization(x)
        x = self.last_activation(x)
        x = self.head(x)
        return x.squeeze(-1)


def build_ablation_model(variant: str, n_features: int, d_out: int, settings: dict | None = None,
                         **overrides) -> AblationExcelFormer:
    """The model of one Table-4 variant (config.ABLATION_VARIANTS) with the paper's settings.
    settings: iai_scope / linear_tokenizer, default config.ABLATION."""
    model_kwargs = {**config.MODEL, **overrides}
    return AblationExcelFormer(d_numerical=n_features, d_out=d_out, categories=None,
                               **config.ABLATION_VARIANTS[variant], **{**config.ABLATION, **(settings or {})},
                               **model_kwargs)
