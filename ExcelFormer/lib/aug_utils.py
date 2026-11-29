import numpy as np
import torch

# All random tensors are generated directly on Xs.device with torch RNG, so a
# training step never waits on a CPU -> GPU copy (the original numpy version
# built masks on the CPU and copied them to the GPU on every batch).


def _beta_rates(b: int, beta: float, device: torch.device) -> torch.Tensor:
    concentration = torch.full((b, 1), float(beta), device=device)
    return torch.distributions.Beta(
        concentration, concentration, validate_args=False
    ).sample()  # b 1


"""Feature-wise Mixup"""
def batch_feat_shuffle(Xs: torch.Tensor, beta=0.5):
    b, f = Xs.shape[0], Xs.shape[1]
    shuffle_rates = _beta_rates(b, beta, Xs.device)
    feat_masks = torch.rand(b, f, device=Xs.device) > shuffle_rates  # b f

    shuffled_sample_ids = torch.randperm(b, device=Xs.device)

    Xs_shuffled = Xs[shuffled_sample_ids]
    mask = feat_masks.unsqueeze(-1) if Xs.ndim == 3 else feat_masks
    Xs_mixup = torch.where(mask, Xs, Xs_shuffled)

    return Xs_mixup, feat_masks, shuffled_sample_ids

"""Dim-wise Mixup"""
def batch_dim_shuffle(Xs: torch.Tensor, beta=0.5):
    b, f, d = Xs.shape
    shuffle_rates = _beta_rates(b, beta, Xs.device)
    dim_masks = torch.rand(b, d, device=Xs.device) < shuffle_rates  # b d

    shuffled_sample_ids = torch.randperm(b, device=Xs.device)

    Xs_shuffled = Xs[shuffled_sample_ids]
    Xs_mixup = torch.where(dim_masks.unsqueeze(1), Xs, Xs_shuffled)  # mask: b 1 d

    return Xs_mixup, shuffle_rates[:, 0].float(), shuffled_sample_ids

"""Naive Mixup"""
def mixup_data(Xs: torch.Tensor, beta=0.5):
    b, f = Xs.shape
    lam = float(np.random.beta(beta, beta))
    shuffle_sample_ids = torch.randperm(b, device=Xs.device)
    mixed_X = lam * Xs + (1 - lam) * Xs[shuffle_sample_ids]
    return mixed_X, lam, shuffle_sample_ids
