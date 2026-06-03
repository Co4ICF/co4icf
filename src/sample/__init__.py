"""Data augmentation sampling module."""

from .base import WaveformSampler, TargetSampler
from .sampler.PPCASampler import PPCASampler
from .sampler.VAESampler import VAESampler
from .sampler.NewVAESampler import ConvVAESampler
from .sampler.KDE3DSampler import KDETargetSampler, KDE3DSampler
from .sampler.DiffusionSampler import DiffusionSamplerV2
from .pipeline import SamplingPipeline

# Backward-compatible alias
Sampler = WaveformSampler

__all__ = [
    "WaveformSampler",
    "TargetSampler",
    "Sampler",
    "PPCASampler",
    "VAESampler",
    "ConvVAESampler",
    "KDETargetSampler",
    "KDE3DSampler",
    "DiffusionSamplerV2",
    "SamplingPipeline",
]
