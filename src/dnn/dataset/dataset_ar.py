import logging
import os
import json
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from src.co4icf.pipeline.schema import GLOBAL_SCALE

logger = logging.getLogger(__name__)

_PHYS_TIME_KEYS = ("boundary_ion_temperature", "ablation_boundary_radius")


class JsonlDatasetAR(Dataset):
    """AR dataset with full in-memory preloading for maximum GPU utilization.

    All JSONL data is parsed once at init and stored as contiguous numpy arrays.
    __getitem__ is pure array slicing — zero disk I/O, zero JSON parsing.
    """

    def __init__(
        self,
        jsonl_path: str,
        target_quantities: Optional[List[str]] = None,
        laser_key: str = "LPOWER",
        target_key: str = "TARGET",
        include_shot_name: bool = True,
        return_all_columns: bool = False,
        return_physics_fields: bool = False,
        max_rows: Optional[int] = None,
        max_len: Optional[int] = None,
        window_len: Optional[int] = None,
        window_stride: Optional[int] = None,
        stop_index_key: Optional[str] = None,
        **_: Any,
    ):
        self.jsonl_path = str(jsonl_path)
        self.target_quantities = (
            list(target_quantities)
            if target_quantities is not None
            else ["TI_mean", "V_mean", "RHO_mean", "RHORDT"]
        )
        self.laser_key = str(laser_key)
        self.target_key = str(target_key)
        self.include_shot_name = bool(include_shot_name)
        self.return_all_columns = bool(return_all_columns)
        self.return_physics_fields = bool(return_physics_fields)
        self.max_rows = None if max_rows is None else int(max_rows)
        self.max_len = None if max_len is None else int(max_len)
        self.window_len = None if window_len is None else int(window_len)
        self.window_stride = None if window_stride is None else int(window_stride)
        self.stop_index_key = None if stop_index_key is None else str(stop_index_key)

        if not os.path.exists(self.jsonl_path):
            raise FileNotFoundError(self.jsonl_path)

        t0 = time.time()
        self._preload()
        t1 = time.time()
        logger.info(
            f"JsonlDatasetAR preloaded {self._n_rows} rows in {t1 - t0:.1f}s "
            f"(y: {self._y.shape}, window_samples: {len(self._window_index)})"
        )

    def _preload(self) -> None:
        s_lw = float(GLOBAL_SCALE.get(self.laser_key, 1.0) or 1.0)
        s_tp = float(GLOBAL_SCALE.get(self.target_key, 1.0) or 1.0)
        qty_scales = np.array(
            [float(GLOBAL_SCALE.get(q, 1.0) or 1.0) for q in self.target_quantities],
            dtype=np.float32,
        )

        lw_list: List[np.ndarray] = []
        tp_list: List[np.ndarray] = []
        y_list: List[np.ndarray] = []
        stop_idx_list: List[int] = []
        valid_len_list: List[int] = []
        shot_names: List[Optional[str]] = []

        phys_bion_list: List[Optional[np.ndarray]] = []
        phys_radius_list: List[Optional[np.ndarray]] = []
        layer_mass_list: List[Optional[np.ndarray]] = []

        n_qty = len(self.target_quantities)
        row_count = 0

        with open(self.jsonl_path, "rb") as f:
            for line in f:
                if self.max_rows is not None and row_count >= self.max_rows:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue

                if self.laser_key not in obj or self.target_key not in obj:
                    continue
                if n_qty > 0 and self.target_quantities[0] not in obj:
                    continue

                lw = np.asarray(obj[self.laser_key], dtype=np.float32).ravel() / s_lw
                tp = np.asarray(obj[self.target_key], dtype=np.float32).ravel() / s_tp

                parts = []
                skip = False
                for qi, q in enumerate(self.target_quantities):
                    if q not in obj:
                        skip = True
                        break
                    arr = np.asarray(obj[q], dtype=np.float32).ravel()
                    parts.append(arr / qty_scales[qi])
                if skip:
                    continue

                seq_len = parts[0].shape[0] if parts else 0
                base_len = self.max_len if self.max_len is not None else seq_len
                base_len = int(base_len)
                if base_len <= 0:
                    continue

                y = np.stack(parts, axis=-1) if parts else np.empty((0, 0), dtype=np.float32)
                if y.shape[0] < base_len:
                    pad = np.zeros((base_len - y.shape[0], n_qty), dtype=np.float32)
                    y = np.concatenate([y, pad], axis=0)
                elif y.shape[0] > base_len:
                    y = y[:base_len]

                stop_idx = max(0, min(seq_len, base_len) - 1)
                if self.stop_index_key is not None and self.stop_index_key in obj:
                    stop_idx = int(obj[self.stop_index_key])
                    stop_idx = max(0, min(stop_idx, base_len - 1))
                elif "CONFINEMENT_TIME" in obj and "TIME_SEQ" in obj:
                    try:
                        time_seq = np.asarray(obj["TIME_SEQ"], dtype=np.float64).ravel()
                        t_stop = float(obj["CONFINEMENT_TIME"])
                        if time_seq.size > 0 and np.isfinite(t_stop):
                            j = int(np.searchsorted(time_seq, t_stop, side="right") - 1)
                            stop_idx = max(0, min(j, base_len - 1))
                    except Exception:
                        pass

                valid_len = max(0, min(stop_idx + 1, base_len))
                if valid_len <= 0:
                    continue

                lw_list.append(lw)
                tp_list.append(tp)
                y_list.append(y)
                stop_idx_list.append(stop_idx)
                valid_len_list.append(valid_len)
                shot_names.append(obj.get("shot_name") if self.include_shot_name else None)

                if self.return_physics_fields:
                    bion = None
                    if "boundary_ion_temperature" in obj:
                        bion = np.asarray(obj["boundary_ion_temperature"], dtype=np.float32).ravel()
                        if bion.shape[0] < base_len:
                            bion = np.pad(bion, (0, base_len - bion.shape[0]))
                        elif bion.shape[0] > base_len:
                            bion = bion[:base_len]
                    phys_bion_list.append(bion)

                    radius = None
                    if "ablation_boundary_radius" in obj:
                        radius = np.asarray(obj["ablation_boundary_radius"], dtype=np.float32).ravel()
                        if radius.shape[0] < base_len:
                            radius = np.pad(radius, (0, base_len - radius.shape[0]))
                        elif radius.shape[0] > base_len:
                            radius = radius[:base_len]
                    phys_radius_list.append(radius)

                    lm = None
                    if "layer_mass" in obj:
                        lm = np.asarray(obj["layer_mass"], dtype=np.float32).ravel()
                    layer_mass_list.append(lm)
                row_count += 1

        self._n_rows = len(y_list)
        self._lw = np.stack(lw_list, axis=0) if lw_list else np.empty((0, 0), dtype=np.float32)
        self._tp = np.stack(tp_list, axis=0) if tp_list else np.empty((0, 0), dtype=np.float32)
        self._y = np.stack(y_list, axis=0) if y_list else np.empty((0, 0, 0), dtype=np.float32)
        self._stop_idx = np.array(stop_idx_list, dtype=np.int32)
        self._valid_len = np.array(valid_len_list, dtype=np.int32)
        self._shot_names = shot_names

        if self.return_physics_fields:
            base_len = self._y.shape[1] if self._y.ndim == 3 else 0
            self._phys_bion = np.stack(
                [b if b is not None else np.zeros(base_len, dtype=np.float32) for b in phys_bion_list], axis=0
            ) if phys_bion_list else None
            self._phys_radius = np.stack(
                [r if r is not None else np.zeros(base_len, dtype=np.float32) for r in phys_radius_list], axis=0
            ) if phys_radius_list else None
            self._layer_mass = layer_mass_list
        else:
            self._phys_bion = None
            self._phys_radius = None
            self._layer_mass = None

        self._window_index: List[tuple] = []
        if self.window_len is not None:
            if self.window_len <= 0:
                raise ValueError(f"window_len must be > 0, got {self.window_len}")
            if self.window_stride is None:
                self.window_stride = self.window_len
            if self.window_stride <= 0:
                raise ValueError(f"window_stride must be > 0, got {self.window_stride}")

            base_len = int(self._y.shape[1]) if self._y.ndim == 3 else 0
            for i in range(self._n_rows):
                vl = int(self._valid_len[i])
                if self.window_len >= base_len or vl <= self.window_len:
                    self._window_index.append((i, 0))
                    continue
                max_start = vl - self.window_len
                starts = list(range(0, max_start + 1, int(self.window_stride)))
                if starts[-1] != max_start:
                    starts.append(max_start)
                for s in starts:
                    self._window_index.append((i, s))
        else:
            for i in range(self._n_rows):
                self._window_index.append((i, 0))

    def __len__(self) -> int:
        return len(self._window_index)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        n = len(self)
        if idx < 0:
            idx = n + idx
        if idx < 0 or idx >= n:
            raise IndexError(idx)

        base_idx, window_start = self._window_index[idx]

        row: Dict[str, Any] = {}

        row["laser_waveform"] = torch.from_numpy(self._lw[base_idx])
        row["target_params"] = torch.from_numpy(self._tp[base_idx])

        base_len = self._y.shape[1]
        stop_idx = int(self._stop_idx[base_idx])
        valid_len = int(self._valid_len[base_idx])

        if self.window_len is not None:
            out_len = self.window_len
            y_slice = self._y[base_idx, window_start : window_start + out_len]
            row["y_seq"] = torch.from_numpy(y_slice.copy())

            wvl = max(0, min(valid_len - window_start, out_len))
            y_mask = torch.zeros(out_len, dtype=torch.bool)
            if wvl > 0:
                y_mask[:wvl] = True
            row["y_mask"] = y_mask

            stop_targets = torch.zeros(out_len, dtype=torch.float32)
            if window_start <= stop_idx < window_start + out_len:
                stop_targets[stop_idx - window_start] = 1.0
            row["stop_targets"] = stop_targets
        else:
            row["y_seq"] = torch.from_numpy(self._y[base_idx].copy())

            y_mask = torch.zeros(base_len, dtype=torch.bool)
            if valid_len > 0:
                y_mask[:valid_len] = True
            row["y_mask"] = y_mask

            stop_targets = torch.zeros(base_len, dtype=torch.float32)
            if base_len > 0:
                stop_targets[stop_idx] = 1.0
            row["stop_targets"] = stop_targets

        row["seq_len"] = int(self._valid_len[base_idx])

        if self.return_physics_fields:
            if self._phys_bion is not None:
                if self.window_len is not None:
                    row["boundary_ion_temperature"] = torch.from_numpy(
                        self._phys_bion[base_idx, window_start : window_start + self.window_len].copy()
                    )
                else:
                    row["boundary_ion_temperature"] = torch.from_numpy(self._phys_bion[base_idx].copy())

            if self._phys_radius is not None:
                if self.window_len is not None:
                    row["ablation_boundary_radius"] = torch.from_numpy(
                        self._phys_radius[base_idx, window_start : window_start + self.window_len].copy()
                    )
                else:
                    row["ablation_boundary_radius"] = torch.from_numpy(self._phys_radius[base_idx].copy())

            if self._layer_mass is not None and self._layer_mass[base_idx] is not None:
                row["layer_mass"] = torch.from_numpy(self._layer_mass[base_idx].copy())

            row["window_start"] = torch.tensor(window_start, dtype=torch.long)

        if self.include_shot_name and self._shot_names[base_idx] is not None:
            row["shot_name"] = self._shot_names[base_idx]

        return row
