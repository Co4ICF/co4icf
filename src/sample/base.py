"""Abstract base classes for waveform and target samplers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class WaveformSampler(ABC):
    """Fit on laser waveform data, generate new waveform samples.

    Subclasses must implement ``fit`` and ``sample``.  Everything else
    (I/O, orchestration, config loading) lives outside this class.
    """

    def __init__(self, config: dict[str, Any] | None = None):
        self.config: dict[str, Any] = config or {}
        self._is_fitted = False

    @abstractmethod
    def fit(self, waveforms: np.ndarray) -> WaveformSampler:
        """Fit the model on waveform data ``(N, D)``."""

    @abstractmethod
    def sample(self, n: int, **kwargs) -> np.ndarray:
        """Generate ``n`` waveform samples, returning ``(n, D)``."""

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    def get_model_info(self) -> dict[str, Any]:
        return {
            "sampler_type": self.__class__.__name__,
            "config": self.config,
            "is_fitted": self.is_fitted,
        }

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(is_fitted={self.is_fitted})"


class TargetSampler(ABC):
    """Fit on target (capsule) parameters, generate new target samples.

    Subclasses must implement ``fit`` and ``sample``.
    """

    def __init__(self, config: dict[str, Any] | None = None):
        self.config: dict[str, Any] = config or {}
        self._is_fitted = False

    @abstractmethod
    def fit(self, targets: np.ndarray) -> TargetSampler:
        """Fit the model on target data ``(N, 3)``."""

    @abstractmethod
    def sample(self, n: int, **kwargs) -> np.ndarray:
        """Generate ``n`` target samples, returning ``(n, 3)``."""

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    def get_model_info(self) -> dict[str, Any]:
        return {
            "sampler_type": self.__class__.__name__,
            "config": self.config,
            "is_fitted": self.is_fitted,
        }

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(is_fitted={self.is_fitted})"
