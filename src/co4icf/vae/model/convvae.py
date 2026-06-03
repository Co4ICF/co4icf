from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _compute_stride2_output_len(input_len: int, n_layers: int) -> int:
    """Each Conv1d(k=4, s=2, p=1) halves the length."""
    L = input_len
    for _ in range(n_layers):
        L = (L + 2 * 1 - 4) // 2 + 1
    return L


class ConvEncoder(nn.Module):
    """1D convolutional encoder with stride-2 downsampling.

    Input: (B, 1, D)  ->  mu (B, latent_dim), logvar (B, latent_dim)
    """

    def __init__(self, input_len: int, latent_dim: int, channels: tuple[int, ...] = (32, 64, 128, 256)):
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
        h = self.conv(x)
        h = h.view(h.size(0), -1)
        return self.mu(h), self.logvar(h)


class ConvDecoder(nn.Module):
    """1D transposed-convolutional decoder with stride-2 upsampling.

    Input: (B, latent_dim)  ->  (B, 1, D)
    """

    def __init__(self, output_len: int, latent_dim: int, channels: tuple[int, ...] = (256, 128, 64, 32),
                 non_negative: bool = False):
        super().__init__()
        n_layers = len(channels)
        self._init_len = _compute_stride2_output_len(output_len, n_layers)
        self._init_ch = channels[0]
        self._target_len = output_len
        self.non_negative = non_negative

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
            x = x[..., : self._target_len]
        if self.non_negative:
            x = F.softplus(x)
        return x


class ConvVAE(nn.Module):
    """1D Convolutional Variational Autoencoder for waveform generation."""

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        enc_channels: tuple[int, ...] = (32, 64, 128, 256),
        non_negative_decoder: bool = False,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        dec_channels = tuple(reversed(enc_channels))
        self.encoder = ConvEncoder(input_dim, latent_dim, enc_channels)
        self.decoder = ConvDecoder(input_dim, latent_dim, dec_channels, non_negative_decoder)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (B, D) -> (B, 1, D)
        return self.encoder(x)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        out = self.decoder(z)  # (B, 1, D)
        return out.squeeze(1)  # (B, D)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decode(z)
        return x_recon, mu, logvar
