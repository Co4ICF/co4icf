import logging
from pathlib import Path
from typing import Any, Dict, Optional

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from src.co4icf.pipeline.schema import GLOBAL_SCALE

logger = logging.getLogger(__name__)


class VAEDataset(Dataset):
    """In-memory HDF5 dataset for VAE training on LPOWER waveforms.

    Preloads all waveforms into RAM on init (701 samples × 160 dims ≈ 1 MB).
    No interpolation — data is already on a uniform time grid.
    """

    def __init__(
        self,
        h5_path: str,
        laser_key: str = "LPOWER",
        target_key: str = "TARGET",
        include_target: bool = False,
        max_rows: Optional[int] = None,
        **_: Any,
    ):
        self.h5_path = str(h5_path)
        self.include_target = bool(include_target)

        if not Path(self.h5_path).exists():
            raise FileNotFoundError(self.h5_path)

        # Preload all data into memory
        self._waveforms: list[np.ndarray] = []
        self._targets: list[np.ndarray] = []

        laser_scale = float(GLOBAL_SCALE.get(laser_key, 1.0) or 1.0)
        target_scale = float(GLOBAL_SCALE.get(target_key, 1.0) or 1.0)

        with h5py.File(self.h5_path, "r") as f:
            shot_keys = list(f["shots"].keys())
            if max_rows is not None:
                shot_keys = shot_keys[:int(max_rows)]
            for k in shot_keys:
                shot = f["shots"][k]
                pq = shot["physical_quantities"] if "physical_quantities" in shot else shot
                self._waveforms.append(np.asarray(pq[laser_key][...]).reshape(-1) / laser_scale)
                if include_target and target_key in pq:
                    self._targets.append(np.asarray(pq[target_key][...]).reshape(-1) / target_scale)

        # Stack into tensors upfront
        self._waveforms_t = torch.as_tensor(np.stack(self._waveforms), dtype=torch.float32)
        del self._waveforms

        if self._targets:
            self._targets_t = torch.as_tensor(np.stack(self._targets), dtype=torch.float32)
            del self._targets
        else:
            self._targets_t = None

        logger.info("VAEDataset: %d samples, waveform shape %s, preloaded to RAM",
                     len(self), tuple(self._waveforms_t.shape))

    def __len__(self) -> int:
        return self._waveforms_t.shape[0]

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row: Dict[str, Any] = {"waveform": self._waveforms_t[idx]}
        if self._targets_t is not None:
            row["target"] = self._targets_t[idx]
        return row
