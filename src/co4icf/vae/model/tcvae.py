"""β-TCVAE: Disentangled VAE with Conv Encoder + Conv/MLP Decoder.

Uses Total Correlation decomposition of KL to achieve disentanglement
without sacrificing reconstruction quality.
"""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _compute_stride2_output_len(input_len: int, n_layers: int) -> int:
    L = input_len
    for _ in range(n_layers):
        L = (L + 2 * 1 - 4) // 2 + 1
    return L


class TCVAEEncoder(nn.Module):
    """1D convolutional encoder for TCVAE."""

    def __init__(self, input_len: int, latent_dim: int, channels: tuple[int, ...] = (32, 64, 128)):
        super().__init__()
        layers: list[nn.Module] = []
        in_ch = 1
        for ch in channels:
            layers.append(nn.Conv1d(in_ch, ch, kernel_size=4, stride=2, padding=1))
            layers.append(nn.BatchNorm1d(ch))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            in_ch = ch
        self.conv = nn.Sequential(*layers)

        self._flat_len = _compute_stride2_output_len(input_len, len(channels))
        self._flat_dim = channels[-1] * self._flat_len
        self.mu = nn.Linear(self._flat_dim, latent_dim)
        self.logvar = nn.Linear(self._flat_dim, latent_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        h = self.conv(x)
        h = h.view(h.size(0), -1)
        return self.mu(h), self.logvar(h)


class TCVAEDecoder(nn.Module):
    """MLP decoder for TCVAE."""

    def __init__(self, output_dim: int, latent_dim: int, hidden_dims: tuple[int, ...] = (256, 128)):
        super().__init__()
        layers: list[nn.Module] = []
        prev = latent_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            prev = h
        layers.append(nn.Linear(prev, output_dim))
        self.backbone = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.backbone(z)


class TCVAEConvDecoder(nn.Module):
    """1D transposed-convolutional decoder for TCVAE (mirrors ConvVAE/SWAE decoder)."""

    def __init__(self, output_len: int, latent_dim: int, channels: tuple[int, ...] = (256, 128, 64, 32)):
        super().__init__()
        n_layers = len(channels)
        self._init_len = _compute_stride2_output_len(output_len, n_layers)
        self._init_ch = channels[0]
        self._target_len = output_len

        self.fc = nn.Linear(latent_dim, channels[0] * self._init_len)

        layers: list[nn.Module] = []
        for i in range(n_layers - 1):
            layers.append(nn.ConvTranspose1d(channels[i], channels[i + 1], kernel_size=4, stride=2, padding=1))
            layers.append(nn.BatchNorm1d(channels[i + 1]))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
        layers.append(nn.ConvTranspose1d(channels[-1], 1, kernel_size=4, stride=2, padding=1))
        self.deconv = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z)
        h = h.view(h.size(0), self._init_ch, self._init_len)
        x = self.deconv(h)
        if x.size(-1) != self._target_len:
            x = x[..., :self._target_len]
        return x.squeeze(1)


class TCVAE(nn.Module):
    """β-TCVAE with Conv Encoder + Conv/MLP Decoder for disentangled waveform representation.

    KL = MI + TC + dim_KL, where:
    - MI: mutual information (preserves reconstruction)
    - TC: total correlation (minimize for disentanglement)
    - dim_KL: dimension-wise KL (keeps marginals close to prior)

    Args:
        decoder_type: "mlp" for MLP decoder, "conv" for ConvTranspose1d decoder.
    """

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        enc_channels: tuple[int, ...] = (32, 64, 128),
        dec_hidden_dims: tuple[int, ...] = (256, 128),
        decoder_type: str = "mlp",
    ):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.encoder = TCVAEEncoder(input_dim, latent_dim, enc_channels)

        if decoder_type == "conv":
            dec_channels = tuple(reversed(enc_channels))
            self.decoder = TCVAEConvDecoder(input_dim, latent_dim, dec_channels)
        else:
            self.decoder = TCVAEDecoder(input_dim, latent_dim, dec_hidden_dims)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.encoder(x)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decode(z)
        return x_recon, z, mu, logvar
