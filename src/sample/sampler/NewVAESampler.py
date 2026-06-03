"""
1D 卷积变分自编码器 (Conv1D-VAE) 采样器

使用带有下采样/上采样的 1D 卷积网络替代 MLP，
更好地捕获激光波形的局部时序结构。

潜空间默认 10 维。
接口对齐 Sampler 基类：fit(waveform_data) / sample(n_samples)
"""

from typing import Dict, Any, Tuple, Optional
from datetime import datetime
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from tqdm import tqdm
from src.sample.base import WaveformSampler
import logging

logger = logging.getLogger(__name__)

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

try:
    from src.sample.sampler.PPCASampler import sample_quality_diagnostics
except Exception:
    def sample_quality_diagnostics(*args, **kwargs) -> Dict[str, Any]:
        raise ImportError("sample_quality_diagnostics 未找到，请确保 PPCASampler 可用")


# ---------------------------------------------------------------------------
# Conv1D VAE 网络
# ---------------------------------------------------------------------------

def _compute_encoder_output_len(input_len: int, n_layers: int) -> int:
    """每层 stride=2, kernel=4, padding=1 => L_out = floor((L_in + 2*1 - 4)/2 + 1) = L_in//2"""
    L = input_len
    for _ in range(n_layers):
        L = (L + 2 * 1 - 4) // 2 + 1
    return L


class _ConvEncoder(nn.Module):
    """
    1D 卷积编码器，逐层 stride-2 下采样。
    输入: (B, 1, D)  输出: mu (B, latent_dim), logvar (B, latent_dim)
    """

    def __init__(self, input_len: int, latent_dim: int,
                 channels: Tuple[int, ...] = (32, 64, 128, 256)):
        super().__init__()
        layers: list[nn.Module] = []
        in_ch = 1
        for ch in channels:
            layers.append(nn.Conv1d(in_ch, ch, kernel_size=4, stride=2, padding=1))
            layers.append(nn.BatchNorm1d(ch))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            in_ch = ch
        self.conv = nn.Sequential(*layers)

        self._flat_len = _compute_encoder_output_len(input_len, len(channels))
        self._flat_dim = channels[-1] * self._flat_len

        self.mu = nn.Linear(self._flat_dim, latent_dim)
        self.logvar = nn.Linear(self._flat_dim, latent_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.conv(x)                       # (B, C_last, L')
        h = h.view(h.size(0), -1)             # (B, C_last * L')
        return self.mu(h), self.logvar(h)


class _ConvDecoder(nn.Module):
    """
    1D 转置卷积解码器，逐层 stride-2 上采样。
    输入: (B, latent_dim)  输出: (B, 1, D)
    """

    def __init__(self, output_len: int, latent_dim: int,
                 channels: Tuple[int, ...] = (256, 128, 64, 32),
                 non_negative: bool = False):
        super().__init__()
        n_layers = len(channels)
        self._init_len = _compute_encoder_output_len(output_len, n_layers)
        self._init_ch = channels[0]
        self._target_len = output_len
        self.non_negative = non_negative

        self.fc = nn.Linear(latent_dim, channels[0] * self._init_len)

        layers: list[nn.Module] = []
        for i in range(n_layers - 1):
            layers.append(nn.ConvTranspose1d(channels[i], channels[i + 1],
                                             kernel_size=4, stride=2, padding=1))
            layers.append(nn.BatchNorm1d(channels[i + 1]))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
        layers.append(nn.ConvTranspose1d(channels[-1], 1,
                                         kernel_size=4, stride=2, padding=1))
        self.deconv = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z)                                       # (B, C0 * L0)
        h = h.view(h.size(0), self._init_ch, self._init_len) # (B, C0, L0)
        x = self.deconv(h)                                   # (B, 1, L_out)
        if x.size(-1) != self._target_len:
            x = x[..., :self._target_len]
        if self.non_negative:
            x = F.softplus(x)
        return x


class _ConvVAE(nn.Module):
    """完整的 1D 卷积 VAE。"""

    def __init__(self, input_len: int, latent_dim: int,
                 enc_channels: Tuple[int, ...] = (32, 64, 128, 256),
                 non_negative_decoder: bool = False):
        super().__init__()
        self.input_len = input_len
        self.latent_dim = latent_dim
        dec_channels = tuple(reversed(enc_channels))
        self.encoder = _ConvEncoder(input_len, latent_dim, enc_channels)
        self.decoder = _ConvDecoder(input_len, latent_dim, dec_channels, non_negative_decoder)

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


# ---------------------------------------------------------------------------
# ConvVAESampler — 对齐 Sampler 基类
# ---------------------------------------------------------------------------

class ConvVAESampler(WaveformSampler):
    """
    基于 1D 卷积 VAE 的波形采样器（带下采样/上采样）。

    接口与 Sampler 基类对齐：
      fit(waveform_data)  ->  self
      sample(n_samples)   ->  np.ndarray (N, D)
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)

        default_config: Dict[str, Any] = {
            'waveform_q': 10,
            'enc_channels': (32, 64, 128, 256),
            'batch_size': 256,
            'epochs': 200,
            'learning_rate': 1e-3,
            'beta': 1.0,
            'random_seed': 42,
            'dtype': np.float32,
            'device': 'cuda' if torch.cuda.is_available() else 'cpu',
            'use_wandb': True,
            'wandb_project': 'ICF_ConvVAE_Sampler',
            'wandb_name': None,
            'wandb_mode': 'offline',
        }
        for k, v in default_config.items():
            if k not in self.config:
                self.config[k] = v

        self.waveform_vae: Optional[_ConvVAE] = None
        self._dims: Dict[str, int] = {'waveform_D': 0}
        self.model_info: Dict[str, Any] = {}
        self._waveform_min: Optional[float] = None
        self._waveform_max: Optional[float] = None

        self._use_standardize: bool = bool(self.config.get('standardize', False))
        self._standardize_method: str = str(self.config.get('standardize_method', 'zscore'))
        self._standardize_epsilon: float = float(self.config.get('standardize_epsilon', 1e-6))
        self._wf_mean: Optional[np.ndarray] = None
        self._wf_std: Optional[np.ndarray] = None

        torch.manual_seed(self.config['random_seed'])
        np.random.seed(self.config['random_seed'])

    # ---- 内部构建 ----

    def _build_models(self, waveform_dim: int) -> None:
        self._dims['waveform_D'] = waveform_dim
        self.waveform_vae = _ConvVAE(
            input_len=waveform_dim,
            latent_dim=int(self.config['waveform_q']),
            enc_channels=tuple(self.config['enc_channels']),
            non_negative_decoder=not self._use_standardize,
        ).to(self.config['device'])

    @staticmethod
    def _vae_loss(x: torch.Tensor, x_recon: torch.Tensor,
                  mu: torch.Tensor, logvar: torch.Tensor,
                  beta: float = 1.0) -> Tuple[torch.Tensor, Dict[str, float]]:
        recon_loss = F.mse_loss(x_recon, x, reduction='mean')
        kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        total = recon_loss + beta * kl
        return total, {'recon': float(recon_loss.item()), 'kl': float(kl.item())}

    def _train_vae(self, data: np.ndarray, vae: _ConvVAE,
                   model_name: str = 'conv_vae') -> Dict[str, Any]:
        device = self.config['device']
        epochs = int(self.config['epochs'])
        batch_size = int(self.config['batch_size'])
        lr = float(self.config['learning_rate'])
        base_beta = float(self.config.get('beta', 1.0))
        beta_start = float(self.config.get('beta_start', base_beta))
        beta_end = float(self.config.get('beta_end', base_beta))
        anneal_epochs = int(self.config.get('beta_anneal_epochs', 0))
        use_wandb = self.config.get('use_wandb', False) and WANDB_AVAILABLE

        x = torch.from_numpy(data.astype(self.config['dtype']))
        loader = DataLoader(TensorDataset(x), batch_size=batch_size, shuffle=True)
        optimizer = torch.optim.Adam(vae.parameters(), lr=lr)

        history: Dict[str, list] = {'loss': [], 'recon': [], 'kl': []}
        vae.train()
        vae.to(device)

        pbar = tqdm(range(epochs), desc=f'[{model_name}] Training', unit='ep')
        for epoch in pbar:
            if anneal_epochs > 0:
                t = min(max(epoch, 0), anneal_epochs) / max(anneal_epochs, 1)
                beta = beta_start + (beta_end - beta_start) * t
            else:
                beta = base_beta

            ep_loss = ep_recon = ep_kl = 0.0
            n_batch = 0
            for (xb,) in loader:
                xb = xb.to(device)
                optimizer.zero_grad(set_to_none=True)
                x_recon, mu, logvar = vae(xb)
                loss, parts = self._vae_loss(xb, x_recon, mu, logvar, beta)
                loss.backward()
                optimizer.step()
                ep_loss += loss.item()
                ep_recon += parts['recon']
                ep_kl += parts['kl']
                n_batch += 1

            if n_batch > 0:
                avg_l = ep_loss / n_batch
                avg_r = ep_recon / n_batch
                avg_k = ep_kl / n_batch
                history['loss'].append(avg_l)
                history['recon'].append(avg_r)
                history['kl'].append(avg_k)
                pbar.set_postfix(loss=f'{avg_l:.4f}', recon=f'{avg_r:.4f}', kl=f'{avg_k:.4f}', β=f'{beta:.3f}')
                if use_wandb:
                    wandb.log({
                        f'{model_name}/epoch': epoch + 1,
                        f'{model_name}/total_loss': avg_l,
                        f'{model_name}/reconstruction_loss': avg_r,
                        f'{model_name}/kl_loss': avg_k,
                        f'{model_name}/beta': beta,
                    })

        return {
            'final_loss': history['loss'][-1] if history['loss'] else None,
            'final_recon': history['recon'][-1] if history['recon'] else None,
            'final_kl': history['kl'][-1] if history['kl'] else None,
            'history': history,
        }

    # ---- Sampler 接口 ----

    def fit(self, waveform_data: np.ndarray) -> 'ConvVAESampler':
        if waveform_data.ndim != 2:
            raise ValueError("waveform_data 必须为二维 (N, D)")

        waveform_dim = waveform_data.shape[1]
        self._build_models(waveform_dim)
        assert self.waveform_vae is not None

        use_wandb = self.config.get('use_wandb', False) and WANDB_AVAILABLE
        if use_wandb:
            wname = self.config.get('wandb_name')
            if wname is None:
                wname = f"ConvVAE_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            wandb.init(
                project=self.config.get('wandb_project', 'ICF_ConvVAE_Sampler'),
                name=wname,
                mode=self.config.get('wandb_mode', 'offline'),
                config={
                    'waveform_q': self.config['waveform_q'],
                    'enc_channels': list(self.config['enc_channels']),
                    'batch_size': self.config['batch_size'],
                    'epochs': self.config['epochs'],
                    'learning_rate': self.config['learning_rate'],
                    'beta': self.config['beta'],
                    'waveform_dim': waveform_dim,
                    'n_train': waveform_data.shape[0],
                },
            )

        wf_train = waveform_data
        if self._use_standardize:
            if self._standardize_method == 'zscore':
                self._wf_mean = waveform_data.mean(axis=0)
                self._wf_std = waveform_data.std(axis=0)
                self._wf_std = np.where(self._wf_std < self._standardize_epsilon,
                                        self._standardize_epsilon, self._wf_std)
                wf_train = (waveform_data - self._wf_mean) / self._wf_std
            elif self._standardize_method == 'minmax':
                self._wf_mean = waveform_data.min(axis=0)
                rng = waveform_data.max(axis=0) - self._wf_mean
                self._wf_std = np.where(rng < self._standardize_epsilon, 1.0, rng)
                wf_train = (waveform_data - self._wf_mean) / self._wf_std

        wf_info = self._train_vae(wf_train, self.waveform_vae, model_name='conv_vae')

        self._waveform_min = float(np.min(waveform_data))
        self._waveform_max = float(np.max(waveform_data))

        data_ranges: Dict[str, Any] = {}
        if self._waveform_min is not None:
            data_ranges['waveform_min'] = self._waveform_min
        if self._waveform_max is not None:
            data_ranges['waveform_max'] = self._waveform_max

        self.model_info = {'waveform': wf_info, 'data_ranges': data_ranges}

        if use_wandb:
            wandb.finish()

        self._is_fitted = True
        return self

    @torch.no_grad()
    def sample(self, n_samples: int, **kwargs) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("模型未拟合，请先调用 fit()")

        apply_constraints = kwargs.get('apply_waveform_constraints', True)
        device = self.config['device']
        dtype = self.config['dtype']

        assert self.waveform_vae is not None
        self.waveform_vae.eval()

        z = torch.randn(n_samples, int(self.config['waveform_q']), device=device)
        wf = self.waveform_vae.decode(z).cpu().numpy().astype(dtype)

        if self._use_standardize and self._wf_mean is not None and self._wf_std is not None:
            wf = wf * self._wf_std + self._wf_mean

        if apply_constraints:
            wf = np.maximum(wf, 0.0)
            if self._waveform_max is not None:
                wf = np.minimum(wf, self._waveform_max)

        return wf

    def get_model_info(self) -> Dict[str, Any]:
        if not self.is_fitted:
            raise RuntimeError("模型未拟合")
        return {
            'config': self.config,
            'model_info': self.model_info,
            'sampler_type': 'ConvVAESampler',
        }

    def evaluate_quality(self, original_waveforms: np.ndarray, generated_waveforms: np.ndarray,
                         original_targets: np.ndarray, generated_targets: np.ndarray) -> Dict[str, Any]:
        return sample_quality_diagnostics(
            original_waveforms, generated_waveforms,
            original_targets, generated_targets,
        )

    def save_model(self, output_dir: Optional[str] = None,
                   filename: Optional[str] = None) -> str:
        import os
        if not self.is_fitted:
            raise RuntimeError("模型未拟合，无法保存权重")
        if self.waveform_vae is None:
            raise RuntimeError("waveform_vae 未初始化")

        if output_dir is None:
            output_dir = os.path.join('data', 'real', 'models')
        os.makedirs(output_dir, exist_ok=True)

        if filename is None:
            filename = f"conv_vae_waveform_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pth"

        save_path = os.path.join(output_dir, filename)
        payload = {
            'model_state_dict': self.waveform_vae.state_dict(),
            'config': self.config,
            'waveform_D': self._dims['waveform_D'],
            'standardize_method': self._standardize_method,
            'standardize_epsilon': self._standardize_epsilon,
            'wf_mean': self._wf_mean,
            'wf_std': self._wf_std,
            'waveform_min': self._waveform_min,
            'waveform_max': self._waveform_max,
        }
        torch.save(payload, save_path)
        logger.info(f"ConvVAE 波形模型权重已保存到: {save_path}")
        return save_path

    @classmethod
    def load_model(cls, model_path: str) -> 'ConvVAESampler':
        """Load a pre-trained ConvVAE waveform model from a ``.pth`` checkpoint.

        The checkpoint must contain ``waveform_D`` and ``config`` so the
        network architecture can be rebuilt before loading weights.
        """
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)

        if 'waveform_D' not in checkpoint:
            raise KeyError(
                f"Checkpoint {model_path} is missing 'waveform_D'. "
                "Re-save the model with the updated save_model() method."
            )

        config = checkpoint['config']
        sampler = cls(config)

        waveform_dim = int(checkpoint['waveform_D'])
        sampler._build_models(waveform_dim)
        sampler.waveform_vae.load_state_dict(checkpoint['model_state_dict'])
        sampler.waveform_vae.eval()

        sampler._standardize_method = checkpoint.get('standardize_method', 'zscore')
        sampler._standardize_epsilon = checkpoint.get('standardize_epsilon', 1e-6)
        sampler._wf_mean = checkpoint.get('wf_mean')
        sampler._wf_std = checkpoint.get('wf_std')
        sampler._use_standardize = sampler._wf_mean is not None
        sampler._waveform_min = checkpoint.get('waveform_min')
        sampler._waveform_max = checkpoint.get('waveform_max')
        sampler._is_fitted = True

        logger.info(f"ConvVAE 波形模型已从 {model_path} 加载 (D={waveform_dim})")
        return sampler
