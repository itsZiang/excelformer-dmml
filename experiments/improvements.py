"""Small improvements of ExcelFormer, each one switchable (see improve.py for the comparison).

1. Periodic tokenizer ("PLR" embeddings, Gorishniy et al., NeurIPS 2022, "On Embeddings for
   Numerical Features in Tabular Deep Learning"): x_i -> ReLU(Linear_i([cos(2*pi*c_i*x_i),
   sin(2*pi*c_i*x_i)])) with learnable frequencies c_i ~ N(0, sigma). Replaces the GLU tokenizer.
2. Feat-Mix + Hid-Mix: every batch uses one of the two, at random (train.py, mix type "feat_hid_mix").
3. EMA of the weights: after every epoch, theta_ema = decay * theta_ema + (1 - decay) * theta (decay
   warmed up at the start). The EMA model is evaluated, picks the best epoch and is reported.
4. Top-k checkpoint ensemble: the predictions of the k epochs with the best validation score are
   averaged (probabilities for classification, values for regression). Costs no extra training.

Second round, aimed at what the first round showed (on the small datasets one epoch is often a
single optimizer step, so a run takes only ~45 Adam steps before its best epoch):
5. More steps per epoch: the batch size is capped at ceil(n_train / min_steps), so every epoch has at
   least min_steps optimizer steps (and the 32-epoch patience covers min_steps times more steps).
6. Hybrid tokenizer: the GLU tokenizer plus a periodic branch with one linear layer shared by all
   features ("PLR-lite", Gorishniy et al. 2022 / TabM 2025). Keeps the GLU tokens and the parameter
   count close to the original, unlike the per-feature periodic tokenizer (1.5M parameters on 62
   features, which collapsed on datasets with ~60 training rows).
7. C-Mixup for regression (Yao et al., NeurIPS 2022, "C-Mixup: Improving Generalization in
   Regression"): Hid-Mix partners are drawn with probability ~ exp(-(y_i - y_j)^2 / (2 bw^2)) instead
   of uniformly, so mixed labels stay plausible. Classification is unchanged.

Round 4, weight ensembles (one model at prediction time, unlike the top-k output ensemble):
8. Weight soups of the k best-validation epochs (Wortsman et al., ICML 2022, "Model soups"; same
   idea as SWA, Izmailov et al., UAI 2018): "uniform" averages the weights of the k checkpoints;
   "greedy" goes through them from the best validation score down and keeps a checkpoint only if
   the averaged model's validation score does not drop.

Round 5:
9. Piecewise-linear encoding (PLE, Gorishniy et al., NeurIPS 2022), the "TODO: replace with PWE" of
   the authors' model. Bins are training-set quantiles of every feature (<= 48 per feature); the
   encoding of x in bin t is 1 for bins below, (x - left_t) / width_t inside, 0 above. As in the
   authors' "version B" of rtdl_num_embeddings, the GLU tokens are kept and a per-feature linear map
   of the encoding is added, initialized at zero: the model starts exactly as the original.
10. HL-Gauss loss for regression (Imani & White, ICML 2018; Farebrother et al. 2024, "Stop
   Regressing"): the head outputs 51 logits over bins spanning the training targets; the target is
   a Gaussian (sigma = 0.75 bin width) integrated over the bins; cross-entropy loss; the prediction is
   the expected value. Hid-Mix mixes the two target distributions with lambda, as for classification.

Round 6:
11. SAM, sharpness-aware minimization (Foret et al., ICLR 2021; for Transformers on small data see
   SAMformer, Ilbert et al., ICML 2024): the gradient is taken at w + rho * g / ||g|| (rho = 0.05, the
   SAM default), then AdamW steps from w. Both passes use the same Hid-Mix and dropout draws.
12. Model selection by validation loss (cross-entropy) instead of validation AUC: recorded in every
   run (train.fit), so it needs no training of its own. For regression the two choose the same epoch.

Round 7:
13. Teacher labels for Feat-Mix samples. The paper criticizes Mixup for interpolating labels
   linearly, yet Feat-Mix does the same (lambda y1 + (1 - lambda) y2). A GBDT teacher
   (sklearn HistGradientBoosting, default settings, fit on the training set) labels the mixed
   input x~ instead. Feat-Mix swaps whole features, so x~ is a real input the teacher can score
   (Hid-Mix mixes hidden dimensions, which a GBDT cannot score). Two variants:
   "label":    target = T(x~)
   "residual": target = lambda y1 + (1 - lambda) y2 + [T(x~) - (lambda T(x1) + (1 - lambda) T(x2))],
               the paper's interpolation plus the teacher's estimate of its non-linear error; it is
               exactly the true label when nothing is mixed.
"""
from __future__ import annotations

import copy
import math
import random

import numpy as np
import scipy.special
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

import config
import data_utils  # noqa: F401  (puts ExcelFormer/ on sys.path)
from bin import ExcelFormer  # noqa: E402

TOKENIZERS = ("glu", "periodic", "hybrid", "ple")


# --------------------------------------------------------------------------- 1. periodic tokenizer
class PeriodicTokenizer(nn.Module):
    """Per feature i: v = [cos(2 pi c_i x_i), sin(2 pi c_i x_i)] (c_i: n_frequencies learnable
    frequencies), token = ReLU(v W_i + b_i) with W_i: (2 * n_frequencies, d_token)."""

    def __init__(self, n_features: int, d_token: int, n_frequencies: int = 48, sigma: float = 0.1) -> None:
        super().__init__()
        self.frequencies = nn.Parameter(torch.randn(n_features, n_frequencies) * sigma)
        self.weight = nn.Parameter(torch.empty(n_features, 2 * n_frequencies, d_token))
        self.bias = nn.Parameter(torch.empty(n_features, d_token))
        bound = 1 / math.sqrt(2 * n_frequencies)  # nn.Linear's default initialization, per feature
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

    @property
    def n_tokens(self) -> int:
        return len(self.weight)

    def forward(self, x_num: Tensor) -> Tensor:
        v = 2 * math.pi * self.frequencies[None] * x_num[:, :, None]       # b f k
        v = torch.cat([torch.cos(v), torch.sin(v)], dim=-1)                 # b f 2k
        return F.relu(torch.einsum("bfk,fkd->bfd", v, self.weight) + self.bias[None])  # b f d


class HybridTokenizer(nn.Module):
    """token_i = GLU_i(x_i) + ReLU(W [cos(2 pi c_i x_i), sin(2 pi c_i x_i)] + b), W shared by all features."""

    def __init__(self, glu: nn.Module, n_features: int, d_token: int, n_frequencies: int = 48,
                 sigma: float = 0.1) -> None:
        super().__init__()
        self.glu = glu
        self.frequencies = nn.Parameter(torch.randn(n_features, n_frequencies) * sigma)
        self.linear = nn.Linear(2 * n_frequencies, d_token)

    @property
    def n_tokens(self) -> int:
        return len(self.frequencies)

    def forward(self, x_num: Tensor) -> Tensor:
        v = 2 * math.pi * self.frequencies[None] * x_num[:, :, None]       # b f k
        periodic = F.relu(self.linear(torch.cat([torch.cos(v), torch.sin(v)], dim=-1)))  # b f d
        return self.glu(x_num) + periodic


def build_model(n_features: int, d_out: int, tokenizer: str = "glu", periodic_sigma: float = 0.1,
                periodic_frequencies: int = 48, bins: list[Tensor] | None = None, **overrides) -> ExcelFormer:
    """The authors' ExcelFormer with the default settings; tokenizer 'periodic' swaps the tokenizer,
    'hybrid' adds a shared periodic branch to the GLU tokenizer."""
    if tokenizer not in TOKENIZERS:
        raise ValueError(f"tokenizer must be one of {TOKENIZERS}, got {tokenizer!r}")
    model = ExcelFormer(d_numerical=n_features, d_out=d_out, categories=None, **{**config.MODEL, **overrides})
    if tokenizer == "periodic":
        model.tokenizer = PeriodicTokenizer(n_features, model.head.in_features, periodic_frequencies,
                                            periodic_sigma)
    elif tokenizer == "hybrid":
        model.tokenizer = HybridTokenizer(model.tokenizer, n_features, model.head.in_features,
                                          periodic_frequencies, periodic_sigma)
    elif tokenizer == "ple":
        if bins is None or len(bins) != n_features:
            raise ValueError("tokenizer 'ple' needs bins for every feature (compute_bins)")
        model.tokenizer = PLETokenizer(model.tokenizer, bins, model.head.in_features)
    return model


# --------------------------------------------------------------------------- 3. EMA of the weights
class WeightEMA:
    """Exponential moving average of a model's parameters, updated once per epoch.
    The decay warms up as min(decay, (1 + t) / (10 + t)) (t = number of updates so far, as in
    TensorFlow's ExponentialMovingAverage), so the average does not lag behind the initial weights."""

    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.n_updates = 0
        self.model = copy.deepcopy(model)
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        decay = min(self.decay, (1 + self.n_updates) / (10 + self.n_updates))
        self.n_updates += 1
        for p_ema, p in zip(self.model.parameters(), model.parameters()):
            p_ema.mul_(decay).add_(p.detach(), alpha=1 - decay)


# --------------------------------------------------------------------------- 4. top-k ensemble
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


# --------------------------------------------------------------------------- 5. more steps per epoch
def capped_batch_size(batch_size: int, n_train: int, min_steps: int) -> int:
    """Largest batch size <= batch_size that still gives min_steps optimizer steps per epoch."""
    if min_steps <= 1:
        return batch_size
    return max(1, min(batch_size, math.ceil(n_train / min_steps)))


# --------------------------------------------------------------------------- 7. C-Mixup
def c_mixup_partners(y: Tensor, bandwidth: float) -> Tensor:
    """For every sample i, a partner j != i drawn with probability ~ exp(-(y_i - y_j)^2 / (2 bw^2))."""
    b = len(y)
    if b == 1:
        return torch.zeros(1, dtype=torch.long, device=y.device)
    distance = (y[:, None] - y[None, :]).float() ** 2
    weights = torch.exp(-distance / (2 * bandwidth ** 2))
    weights.fill_diagonal_(0)
    weights = weights + 1e-12 * (1 - torch.eye(b, device=y.device))  # never an all-zero row
    return torch.multinomial(weights, 1).squeeze(1)


def hidden_mix_forward(model: nn.Module, x: Tensor, beta: float, partners: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """The authors' Hid-Mix (lib.batch_dim_shuffle) with given partners instead of a random permutation:
    every embedding dimension is kept with probability lam ~ Beta(beta, beta), else taken from the partner.
    Returns (prediction, lam, partners) like model(x, None, mixup=True, mtype="hidden_mix")."""
    b = len(x)
    rates = torch.distributions.Beta(torch.full((b, 1), float(beta), device=x.device),
                                     torch.full((b, 1), float(beta), device=x.device),
                                     validate_args=False).sample()  # b 1

    def mix(module: nn.Module, inputs: tuple, tokens: Tensor) -> Tensor:
        keep = torch.rand(b, tokens.shape[-1], device=x.device) < rates   # b d
        return torch.where(keep.unsqueeze(1), tokens, tokens[partners])

    handle = model.tokenizer.register_forward_hook(mix)
    try:
        prediction = model(x, None)
    finally:
        handle.remove()
    return prediction, rates[:, 0].float(), partners


# --------------------------------------------------------------------------- 8. weight soups
class TopKWeights:
    """Copies of the weights of the k epochs with the best validation score (same order as TopK)."""

    def __init__(self, k: int) -> None:
        self.k = k
        self.items: list[tuple[float, int, dict[str, Tensor]]] = []  # (val score, epoch, state dict)

    def add(self, val_score: float, epoch: int, model: nn.Module) -> None:
        if len(self.items) >= self.k and val_score <= self.items[-1][0]:
            return  # not in the top k (on ties the earlier epoch stays, as in TopK)
        state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
        self.items.append((val_score, epoch, state))
        self.items.sort(key=lambda item: (-item[0], item[1]))
        del self.items[self.k:]

    def scores(self, model: nn.Module, evaluate) -> dict:
        """Uniform and greedy soup; evaluate(model) -> (val score, test score, prediction)."""
        soup = copy.deepcopy(model)

        def score_of(states: list[dict[str, Tensor]]) -> tuple[float, float]:
            soup.load_state_dict(average_weights(states))
            val, test, _ = evaluate(soup)
            return val, test

        uniform_val, uniform_test = score_of([item[2] for item in self.items])
        greedy = [self.items[0]]
        greedy_val, greedy_test = score_of([self.items[0][2]])  # = the best epoch alone
        for item in self.items[1:]:
            val, test = score_of([g[2] for g in greedy] + [item[2]])
            if val >= greedy_val:
                greedy.append(item)
                greedy_val, greedy_test = val, test
        del soup
        return {"soup_k": self.k, "soup_epochs": [item[1] for item in self.items],
                "val_score_uniform_soup": uniform_val, "test_score_uniform_soup": uniform_test,
                "greedy_soup_epochs": [item[1] for item in greedy],
                "val_score_greedy_soup": greedy_val, "test_score_greedy_soup": greedy_test}


def average_weights(states: list[dict[str, Tensor]]) -> dict[str, Tensor]:
    """Element-wise mean of floating-point tensors; other tensors are taken from the first state."""
    return {name: torch.stack([s[name] for s in states]).mean(0) if states[0][name].is_floating_point()
            else states[0][name] for name in states[0]}


# --------------------------------------------------------------------------- 9. piecewise-linear encoding
def compute_bins(X_train: Tensor, n_bins: int = 48) -> list[Tensor]:
    """Bin edges per feature: distinct training-set quantiles (fewer than n_bins + 1 on small data)."""
    levels = torch.linspace(0, 1, n_bins + 1, dtype=torch.float64)
    # unique after the cast to float32: two float64 quantiles can round to the same float32 (width 0)
    return [torch.unique(torch.quantile(X_train[:, j].double().cpu(), levels).float())
            for j in range(X_train.shape[1])]


class PiecewiseLinearEncoding(nn.Module):
    """x (b, f) -> (b, f, T): per bin t of feature j, clamp((x - left) / width, 0, 1); the first bin is
    not clipped below and the last not above (values outside the training range). Padding is 0."""

    def __init__(self, bins: list[Tensor]) -> None:
        super().__init__()
        n_bins = [max(len(edges) - 1, 0) for edges in bins]
        T = max(max(n_bins), 1)
        left, width = torch.zeros(len(bins), T), torch.ones(len(bins), T)
        low, high = torch.zeros(len(bins), T), torch.ones(len(bins), T)
        mask = torch.zeros(len(bins), T)
        for j, (edges, n) in enumerate(zip(bins, n_bins)):
            if n == 0:
                continue  # constant feature: no encoding, only the GLU token
            left[j, :n], width[j, :n], mask[j, :n] = edges[:-1], edges[1:] - edges[:-1], 1.0
            low[j, 0], high[j, n - 1] = -math.inf, math.inf
            if n > 1:
                high[j, 0], low[j, n - 1] = 1.0, 0.0
        for name, value in [("left", left), ("width", width), ("low", low), ("high", high), ("mask", mask)]:
            self.register_buffer(name, value)

    def forward(self, x: Tensor) -> Tensor:
        ratio = (x[:, :, None] - self.left) / self.width
        return torch.minimum(torch.maximum(ratio, self.low), self.high) * self.mask


class PLETokenizer(nn.Module):
    """token_j = GLU_j(x_j) + PLE(x_j) @ W_j, W_j: (T, d) initialized at zero ("version B")."""

    def __init__(self, glu: nn.Module, bins: list[Tensor], d_token: int) -> None:
        super().__init__()
        self.glu = glu
        self.encoding = PiecewiseLinearEncoding(bins)
        self.weight = nn.Parameter(torch.zeros(len(bins), self.encoding.left.shape[1], d_token))

    @property
    def n_tokens(self) -> int:
        return len(self.weight)

    def forward(self, x_num: Tensor) -> Tensor:
        return self.glu(x_num) + torch.einsum("bft,ftd->bfd", self.encoding(x_num), self.weight)


# --------------------------------------------------------------------------- 10. HL-Gauss loss
class HLGauss:
    """Regression as classification over n_bins bins spanning the training targets (+10% margin)."""

    def __init__(self, y_train: Tensor, n_bins: int = 51, sigma_ratio: float = 0.75, margin: float = 0.1) -> None:
        low, high = float(y_train.min()), float(y_train.max())
        pad = margin * (high - low) if high > low else 1.0
        self.edges = torch.linspace(low - pad, high + pad, n_bins + 1, device=y_train.device)
        self.centers = (self.edges[1:] + self.edges[:-1]) / 2
        self.sigma = sigma_ratio * float(self.edges[1] - self.edges[0])
        self.n_bins = n_bins

    def target(self, y: Tensor) -> Tensor:
        cdf = torch.special.ndtr((self.edges[None] - y[:, None]) / self.sigma)  # b, n_bins + 1
        probability = cdf[:, 1:] - cdf[:, :-1]
        return probability / (cdf[:, -1:] - cdf[:, :1]).clamp_min(1e-12)

    def loss(self, logits: Tensor, y: Tensor, lam: Tensor | None = None, y_other: Tensor | None = None) -> Tensor:
        target = self.target(y)
        if lam is not None:
            target = lam[:, None] * target + (1 - lam[:, None]) * self.target(y_other)
        return -(target * F.log_softmax(logits, dim=-1)).sum(-1).mean()

    def predict(self, logits: Tensor) -> Tensor:
        return F.softmax(logits.float(), dim=-1) @ self.centers


# --------------------------------------------------------------------------- 11. SAM
def get_rng_state() -> tuple:
    return (random.getstate(), torch.get_rng_state(),
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def set_rng_state(state: tuple) -> None:
    random.setstate(state[0])
    torch.set_rng_state(state[1])
    if state[2] is not None:
        torch.cuda.set_rng_state_all(state[2])


def sam_step(model: nn.Module, optimizer: torch.optim.Optimizer, rho: float, closure) -> None:
    """One SAM step. The gradients at w must already be in .grad; closure() recomputes the same loss.
    Moves to w + e with e = rho * g / ||g||, takes the gradient there, moves back to w, then steps."""
    params = [p for p in model.parameters() if p.grad is not None]
    with torch.no_grad():
        norm = torch.norm(torch.stack([p.grad.norm(2) for p in params]), 2)
        scale = rho / (norm + 1e-12)
        perturbations = [p.grad * scale for p in params]
        for p, e in zip(params, perturbations):
            p.add_(e)
    optimizer.zero_grad(set_to_none=True)
    with torch.enable_grad():
        closure().backward()
    with torch.no_grad():
        for p, e in zip(params, perturbations):
            p.sub_(e)
    optimizer.step()


# --------------------------------------------------------------------------- 13. teacher labels
class GBDTTeacher:
    """HistGradientBoosting with default settings, fit on the training set. Called on model inputs,
    returns P(class 1) (binary), class probabilities (multiclass) or the standardized target."""

    def __init__(self, X_train: Tensor, y_train: Tensor, task: str, seed: int = 0) -> None:
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
        self.task = task
        X, y = X_train.detach().cpu().numpy(), y_train.detach().cpu().numpy()
        if task == "regression":
            self.model = HistGradientBoostingRegressor(random_state=seed).fit(X, y)
        else:
            self.model = HistGradientBoostingClassifier(random_state=seed).fit(X, y.astype(np.int64))

    def __call__(self, X: Tensor) -> Tensor:
        X_np = X.detach().cpu().numpy()
        if self.task == "regression":
            out = self.model.predict(X_np)
        elif self.task == "binclass":
            out = self.model.predict_proba(X_np)[:, 1]
        else:
            out = self.model.predict_proba(X_np)
        return torch.as_tensor(out, dtype=torch.float32, device=X.device)


def teacher_targets(teacher: GBDTTeacher, mode: str, x: Tensor, masks: Tensor, shuffled: Tensor,
                    lam: Tensor, y: Tensor, n_classes: int | None = None) -> Tensor:
    """Soft targets for a Feat-Mix batch. masks (b, f): True = the feature is kept from x."""
    x_mixed = torch.where(masks, x, x[shuffled])
    t_mixed = teacher(x_mixed)
    if mode == "label":
        return t_mixed
    if mode != "residual":
        raise ValueError(f"teacher mode must be 'label' or 'residual', got {mode!r}")
    y_shuffled = y[shuffled]
    if teacher.task == "multiclass":
        y, y_shuffled = F.one_hot(y.long(), n_classes).float(), F.one_hot(y_shuffled.long(), n_classes).float()
        lam_ = lam[:, None]
    else:
        lam_ = lam
    t_own, t_other = teacher(x), teacher(x[shuffled])
    target = lam_ * y + (1 - lam_) * y_shuffled + t_mixed - (lam_ * t_own + (1 - lam_) * t_other)
    if teacher.task == "multiclass":
        target = target.clamp_min(0)
        return target / target.sum(-1, keepdim=True).clamp_min(1e-12)
    return target.clamp(0, 1) if teacher.task == "binclass" else target
