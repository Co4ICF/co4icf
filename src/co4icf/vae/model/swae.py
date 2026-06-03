from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _get_act(name: str) -> nn.Module:
    match name.lower():
        case "leakyrelu":
            return nn.LeakyReLU(0.2, inplace=True)
        case "elu":
            return nn.ELU(inplace=True)
        case _:
            return nn.ReLU(inplace=True)


class SWAEEncoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int, hidden_dims: tuple[int, ...] = (256, 128),
                 activation: str = "relu", use_bn: bool = False):
        super().__init__()
        act_fn = _get_act(activation)
        layers: list[nn.Module] = []
        prev = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            if use_bn:
                layers.append(nn.BatchNorm1d(h))
            layers.append(act_fn)
            prev = h
        self.backbone = nn.Sequential(*layers)
        self.fc = nn.Linear(prev, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.backbone(x))


class SWAEDecoder(nn.Module):
    def __init__(self, output_dim: int, latent_dim: int, hidden_dims: tuple[int, ...] = (128, 256),
                 non_negative: bool = False, activation: str = "relu", use_bn: bool = False):
        super().__init__()
        act_fn = _get_act(activation)
        layers: list[nn.Module] = []
        prev = latent_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            if use_bn:
                layers.append(nn.BatchNorm1d(h))
            layers.append(act_fn)
            prev = h
        layers.append(nn.Linear(prev, output_dim))
        self.backbone = nn.Sequential(*layers)
        self.non_negative = non_negative

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.backbone(z)
        if self.non_negative:
            x = F.softplus(x)
        return x


def sliced_wasserstein_distance(z: torch.Tensor, n_projections: int = 128) -> torch.Tensor:
    """Compute sliced Wasserstein distance between z and N(0, I).

    Projects both the latent samples and prior samples onto random directions,
    sorts the 1D projections, and averages the L2 distance between sorted values.
    """
    latent_dim = z.shape[1]
    device = z.device
    batch_size = z.shape[0]

    # Random projection directions on the unit sphere
    directions = torch.randn(n_projections, latent_dim, device=device)
    directions = directions / directions.norm(dim=1, keepdim=True)

    # Prior samples from N(0, I)
    z_prior = torch.randn(batch_size, latent_dim, device=device)

    # Project: (n_projections, latent_dim) @ (latent_dim, batch_size) -> (n_projections, batch_size)
    z_proj = directions @ z.T
    z_prior_proj = directions @ z_prior.T

    # Sort along batch dimension and compute L2
    z_sorted = torch.sort(z_proj, dim=1).values
    z_prior_sorted = torch.sort(z_prior_proj, dim=1).values

    return (z_sorted - z_prior_sorted).pow(2).mean()


class SWAE(nn.Module):
    """Sliced-Wasserstein Autoencoder for waveform generation.

    Unlike VAE which uses KL divergence, SWAE uses the Sliced-Wasserstein
    distance to match the latent distribution to the prior.
    """

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        hidden_dims: tuple[int, ...] = (256, 128),
        n_projections: int = 128,
        non_negative_decoder: bool = False,
        activation: str = "relu",
        use_bn: bool = False,
        skip_connection: bool = False,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.n_projections = n_projections
        self.skip_connection = skip_connection
        self.encoder = SWAEEncoder(input_dim, latent_dim, hidden_dims, activation, use_bn)
        self.decoder = SWAEDecoder(input_dim, latent_dim, tuple(reversed(hidden_dims)), non_negative_decoder, activation, use_bn)
        if skip_connection:
            # Learnable gate: sigmoid(g) * x + (1 - sigmoid(g)) * decoder(z)
            self.gate = nn.Parameter(torch.zeros(input_dim))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        # Add noise for regularization (like VAE reparameterization but simpler)
        if self.training:
            z = z + 0.01 * torch.randn_like(z)
        x_recon = self.decode(z)
        if self.skip_connection:
            g = torch.sigmoid(self.gate)
            x_recon = g * x + (1 - g) * x_recon
        return x_recon, z
