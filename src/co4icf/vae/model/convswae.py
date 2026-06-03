from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _compute_stride2_output_len(input_len: int, n_layers: int) -> int:
    L = input_len
    for _ in range(n_layers):
        L = (L + 2 * 1 - 4) // 2 + 1
    return L


class ConvSWAEEncoder(nn.Module):
    """1D convolutional encoder for SWAE (outputs z directly, no mu/logvar)."""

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
        self.fc = nn.Linear(self._flat_dim, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        h = self.conv(x)
        h = h.view(h.size(0), -1)
        return self.fc(h)


class ConvSWAEDecoder(nn.Module):
    """1D transposed-convolutional decoder for SWAE (same as ConvVAE decoder)."""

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
            x = x[..., :self._target_len]
        if self.non_negative:
            x = F.softplus(x)
        return x.squeeze(1)


class ConvSWAE(nn.Module):
    """1D Convolutional Sliced-Wasserstein Autoencoder for waveform generation.

    Combines ConvVAE's convolutional architecture with SWAE's distribution matching.
    No KL divergence — uses Sliced-Wasserstein distance on latent codes.
    """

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
        self.encoder = ConvSWAEEncoder(input_dim, latent_dim, enc_channels)
        self.decoder = ConvSWAEDecoder(input_dim, latent_dim, dec_channels, non_negative_decoder)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        if self.training:
            z = z + 0.01 * torch.randn_like(z)
        x_recon = self.decode(z)
        return x_recon, z
