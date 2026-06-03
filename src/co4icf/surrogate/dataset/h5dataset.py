import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from src.co4icf.pipeline.schema import GLOBAL_SCALE

logger = logging.getLogger(__name__)

DEFAULT_TIME_START = 0.0
DEFAULT_TIME_STOP = 8.0
DEFAULT_TIME_STEP = 0.05


def _build_time_seq(
    time_start: float,
    time_stop: float,
    time_step: float,
) -> np.ndarray:
    """Build a uniform time grid in ns."""
    return np.arange(time_start, time_stop, time_step, dtype=np.float64)


def _interp_1d(time_seq: np.ndarray, t: np.ndarray, y: np.ndarray) -> np.ndarray:
    t = np.asarray(t).reshape(-1)
    y = np.asarray(y).reshape(-1)

    if t.size < 2 or y.size < 2:
        return np.full_like(time_seq, np.nan, dtype=np.float64)

    order = np.argsort(t)
    return np.interp(time_seq, t[order], y[order]).astype(np.float64, copy=False)


class H5Dataset(Dataset):
    """Lazy HDF5 dataset for the NAR training path.

    Supports both v1 (with physical_quantities/ sub-group) and v2 (flat)
    schema layouts transparently.  TIME is always expected in ns.
    """

    _REQUIRED_COLS = (
        "layer_mass",
        "ablation_boundary",
        "boundary_ion_temperature",
        "new_ablation_boundary",
        "new_ablation_boundary_radius",
        "new_ablation_mass_avg_density",
        "new_ablation_mass_avg_velocity",
        "new_ablation_mass_avg_temperature",
    )

    def __init__(
        self,
        h5_path: str,
        target_quantities: Optional[List[str]] = None,
        laser_key: str = "LPOWER",
        target_key: str = "TARGET",
        include_shot_name: bool = True,
        return_all_columns: bool = False,
        max_rows: Optional[int] = None,
        time_start: float = DEFAULT_TIME_START,
        time_stop: float = DEFAULT_TIME_STOP,
        time_step: float = DEFAULT_TIME_STEP,
        **_: Any,
    ):
        self.h5_path = str(h5_path)
        self.target_quantities = (
            list(target_quantities)
            if target_quantities is not None
            else ["TI_mean", "V_mean", "RHO_mean", "RHORDT"]
        )
        self.laser_key = str(laser_key)
        self.target_key = str(target_key)
        self.include_shot_name = bool(include_shot_name)
        self.return_all_columns = bool(return_all_columns)
        self.max_rows = None if max_rows is None else int(max_rows)
        self.time_start = float(time_start)
        self.time_stop = float(time_stop)
        self.time_step = float(time_step)

        if not Path(self.h5_path).exists():
            raise FileNotFoundError(self.h5_path)

        self._handle: Optional[h5py.File] = None
        self._handle_pid: Optional[int] = None
        self._shot_keys = self._load_shot_keys()

    def _load_shot_keys(self) -> List[str]:
        with h5py.File(self.h5_path, "r") as handle:
            shots_group = handle["shots"]
            keys = [str(key) for key in shots_group.keys()]
        if self.max_rows is not None:
            keys = keys[: self.max_rows]
        return keys

    @staticmethod
    def _as_float_tensor(value: Any) -> torch.Tensor:
        array = np.asarray(value)
        if array.ndim == 0:
            return torch.tensor(float(array), dtype=torch.float32)
        return torch.as_tensor(array.reshape(-1), dtype=torch.float32)

    def _ensure_handle(self) -> h5py.File:
        pid = os.getpid()
        if self._handle is None or self._handle_pid != pid:
            if self._handle is not None:
                try:
                    self._handle.close()
                except Exception:
                    pass
            self._handle = h5py.File(self.h5_path, "r")
            self._handle_pid = pid
        return self._handle

    @staticmethod
    def _data_group(shot: h5py.Group) -> h5py.Group:
        """Return the group holding datasets for a shot.

        v1 simu files nest data under ``physical_quantities/``; v2 files
        store them flat under the shot group.
        """
        if "physical_quantities" in shot:
            return shot["physical_quantities"]
        return shot

    def _get_time_info(self, record: h5py.Group) -> tuple[h5py.Group, np.ndarray, np.ndarray]:
        pq = self._data_group(record)
        if "TIME" not in pq:
            raise KeyError(f"Missing key 'TIME' in shot '{record.name}'")
        t_raw = np.asarray(pq["TIME"][...]).reshape(-1)
        time_seq = _build_time_seq(
            time_start=self.time_start,
            time_stop=self.time_stop,
            time_step=self.time_step,
        )
        return pq, t_raw, time_seq

    def _read_raw_tensor(self, pq: h5py.Group, key: str, shot_key: str) -> torch.Tensor:
        if key not in pq:
            raise KeyError(f"Missing key '{key}' in shot '{shot_key}'")
        return self._as_float_tensor(pq[key][...]).reshape(-1)

    def _read_interp_tensor(
        self,
        pq: h5py.Group,
        key: str,
        t_raw: np.ndarray,
        time_seq: np.ndarray,
        shot_key: str,
    ) -> torch.Tensor:
        if key not in pq:
            raise KeyError(f"Missing key '{key}' in shot '{shot_key}'")
        values = _interp_1d(time_seq, t_raw, pq[key][...])
        return self._as_float_tensor(values).reshape(-1)

    def __len__(self) -> int:
        return len(self._shot_keys)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        n = len(self)
        if idx < 0:
            idx = n + idx
        if idx < 0 or idx >= n:
            raise IndexError(idx)

        shot_key = self._shot_keys[idx]
        record = self._ensure_handle()["shots"][shot_key]
        pq, t_raw, time_seq = self._get_time_info(record)

        row: Dict[str, Any] = {}

        if self.return_all_columns:
            row["layer_mass"] = self._read_raw_tensor(pq, "layer_mass", shot_key)
            for key in self._REQUIRED_COLS[1:]:
                row[key] = self._read_interp_tensor(pq, key, t_raw, time_seq, shot_key)

        if self.laser_key in pq:
            waveform = self._read_interp_tensor(pq, self.laser_key, t_raw, time_seq, shot_key)
            scale = float(GLOBAL_SCALE.get(self.laser_key, 1.0) or 1.0)
            row["laser_waveform"] = waveform / scale

        if self.target_key in pq:
            target_params = self._read_raw_tensor(pq, self.target_key, shot_key)
            scale = float(GLOBAL_SCALE.get(self.target_key, 1.0) or 1.0)
            row["target_params"] = target_params / scale

        parts: List[torch.Tensor] = []
        for qty in self.target_quantities:
            if qty not in pq:
                continue
            target = self._read_interp_tensor(pq, qty, t_raw, time_seq, shot_key)
            scale = float(GLOBAL_SCALE.get(qty, 1.0) or 1.0)
            parts.append(target / scale)
        row["output"] = torch.cat(parts, dim=0).reshape(-1) if parts else torch.empty((0,), dtype=torch.float32)

        if self.include_shot_name:
            row["shot_name"] = shot_key
        return row

    def close(self) -> None:
        if self._handle is not None:
            try:
                self._handle.close()
            finally:
                self._handle = None
                self._handle_pid = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_handle"] = None
        state["_handle_pid"] = None
        return state

    def __del__(self) -> None:
        self.close()
