from typing import Dict, Tuple

import torch
import torch.nn.functional as F

from src.co4icf.vae.model.swae import sliced_wasserstein_distance


def vae_loss(
    x: torch.Tensor,
    x_recon: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """VAE loss = MSE reconstruction + beta * KL divergence."""
    recon_loss = F.mse_loss(x_recon, x, reduction="mean")
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    total = recon_loss + beta * kl
    return total, {"recon": float(recon_loss.item()), "kl": float(kl.item())}


def swae_loss(
    x: torch.Tensor,
    x_recon: torch.Tensor,
    z: torch.Tensor,
    n_projections: int = 128,
    beta: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """SWAE loss = MSE reconstruction + beta * Sliced-Wasserstein distance."""
    recon_loss = F.mse_loss(x_recon, x, reduction="mean")
    sw = sliced_wasserstein_distance(z, n_projections)
    total = recon_loss + beta * sw
    return total, {"recon": float(recon_loss.item()), "sw": float(sw.item())}


def tcvae_loss(
    x: torch.Tensor,
    x_recon: torch.Tensor,
    z: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    alpha: float = 1.0,
    beta_tc: float = 5.0,
    gamma: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """β-TCVAE loss = Recon + α·MI + β·TC + γ·dim_KL.

    Decomposes KL divergence into:
    - MI: mutual information between x and z (preserves reconstruction)
    - TC: total correlation (minimize for disentanglement)
    - dim_KL: dimension-wise KL (keeps each marginal close to N(0,1))

    Uses minibatch weighted sampling (minibatch-MWS) for TC estimation.
    z must be the reparameterized sample from the encoder (NOT detached).
    """
    batch_size = mu.shape[0]
    latent_dim = mu.shape[1]
    log2pi = torch.log(torch.tensor(2 * torch.pi, device=mu.device, dtype=mu.dtype))

    # log q(z_i | x_j) for all pairs (i, j): shape (B, B)
    # z_i: (B, 1, D), mu_j: (1, B, D), logvar_j: (1, B, D)
    z_expand = z.unsqueeze(1)
    mu_expand = mu.unsqueeze(0)
    logvar_expand = logvar.unsqueeze(0)

    log_qzx_all = -0.5 * (
        latent_dim * log2pi
        + logvar_expand.sum(dim=2)
        + ((z_expand - mu_expand).pow(2) / logvar_expand.exp()).sum(dim=2)
    )  # (B, B): [i,j] = log q(z_i | x_j)

    # log q(z_i) = log 1/M * sum_j q(z_i | x_j)
    log_qz = torch.logsumexp(log_qzx_all, dim=1) - torch.log(
        torch.tensor(batch_size, dtype=mu.dtype, device=mu.device)
    )

    # log prod_d q(z_i_d) = sum_d log [1/M * sum_j q(z_i_d | x_j_d)]
    # Per-dimension: log q(z_d | x_j_d) = -0.5*(log2pi + logvar_j_d + (z_d - mu_j_d)^2/exp(logvar_j_d))
    log_qzd_all = -0.5 * (
        log2pi + logvar_expand + (z_expand - mu_expand).pow(2) / logvar_expand.exp()
    )  # (B, B, D)

    log_qz_prod = (
        torch.logsumexp(log_qzd_all, dim=1)
        - torch.log(torch.tensor(batch_size, dtype=mu.dtype, device=mu.device))
    ).sum(dim=1)  # (B,)

    # log q(z|x_i) = diagonal: log q(z_i | x_i)
    log_qzx_diag = log_qzx_all.diag()

    # MI = E[log q(z|x) - log q(z)]
    mi = (log_qzx_diag - log_qz).mean()

    # TC = E[log q(z) - sum_d log q(z_d)]
    tc = (log_qz - log_qz_prod).mean()

    # dim_KL = sum_d E_x[KL(q(z_d|x) || p(z_d))]
    dim_kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1).mean()

    # Reconstruction loss
    recon_loss = F.mse_loss(x_recon, x, reduction="mean")

    total = recon_loss + alpha * mi + beta_tc * tc + gamma * dim_kl

    return total, {
        "recon": float(recon_loss.item()),
        "mi": float(mi.item()),
        "tc": float(tc.item()),
        "dim_kl": float(dim_kl.item()),
        "kl_total": float((mi + tc + dim_kl).item()),
    }
