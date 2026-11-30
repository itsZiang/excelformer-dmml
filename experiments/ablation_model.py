"""ExcelFormer with switchable SPA, IAI and GLU, for the additive study of the paper's Table 4.

Paper, Sec. 6.4: "the baseline model employs an ExcelFormer with the vanilla self-attention
module initialized using typical Kaiming initialization, along with a vanilla MLP-based FFN".

    spa  on:  semi-permeable attention, i.e. the authors' causal mask over the features sorted by
              mutual information (feature i attends only to features j <= i)
         off: vanilla self-attention, every feature attends to every feature
    iai  on:  interaction-attenuated initialization, scale config.MODEL["init_scale"] (0.01) for
              W_q, W_k, W_v and for the first linear layer of the feed-forward block, as in the
              authors' code (bin/excel_former.py)
         off: typical Kaiming uniform initialization (scale 1, the default of nn.Linear)
    glu  on:  tanh-GLU: Linear(d, 2d) -> a * tanh(b)
         off: vanilla FFN: Linear(d, d) -> ReLU -> Linear(d, d), the same 2*d*d weights as the GLU
              ("both the vanilla FFN and GLU employ two fully connection layers ... similar
              computational costs", paper Sec. 3)

Everything else (GLU embedding tokenizer, pre-normalization, last_fc over the tokens, PReLU,
head) is the authors' ExcelFormer. With spa = iai = glu = True this model is the authors'
ExcelFormer, parameter for parameter (checked by test_ablation.py).
"""
from __future__ import annotations

import typing as ty

import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as nn_init
from torch import Tensor

import config
import data_utils  # noqa: F401  (puts ExcelFormer/ on sys.path)
from bin import ExcelFormer  # noqa: E402
from bin.excel_former import attenuated_kaiming_uniform_  # noqa: E402


class AblationExcelFormer(ExcelFormer):
    def __init__(self, *, spa: bool, iai: bool, glu: bool, init_scale: float | None = None, **model_kwargs):
        if init_scale is None:
            init_scale = config.MODEL["init_scale"]
        init_scale = init_scale if iai else 1.0
        super().__init__(init_scale=init_scale, **model_kwargs)
        self.spa, self.iai, self.glu = spa, iai, glu
        if not glu:
            d = model_kwargs["d_token"]
            for layer in self.layers:
                layer["linear0"] = nn.Linear(d, d)
                layer["linear1"] = nn.Linear(d, d)
                attenuated_kaiming_uniform_(layer["linear0"].weight, scale=init_scale)  # like the GLU's linear0
                attenuated_kaiming_uniform_(layer["linear1"].weight)                    # like W_out: scale 1
                nn_init.zeros_(layer["linear0"].bias)
                nn_init.zeros_(layer["linear1"].bias)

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


def build_ablation_model(variant: str, n_features: int, d_out: int, **overrides) -> AblationExcelFormer:
    """The model of one Table-4 variant (config.ABLATION_VARIANTS) with the paper's settings."""
    model_kwargs = {**config.MODEL, **overrides}
    return AblationExcelFormer(d_numerical=n_features, d_out=d_out, categories=None,
                               **config.ABLATION_VARIANTS[variant], **model_kwargs)
