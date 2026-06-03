import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from src.co4icf.pipeline.schema import GLOBAL_SCALE

logger = logging.getLogger(__name__)


class JsonlDataset(Dataset):
    """
    Columnar in-memory dataset backed by shared memory tensors.

    All numeric fields are stored as a single 2-D tensor per column
    (shape [N, feature_dim]) placed in shared memory via share_memory_().
    When DataLoader forks worker processes the tensors are truly shared
    (no copy-on-write page duplication), keeping RAM flat during training.

    String fields (shot_name) are kept in a plain Python list; they are
    only accessed in the main process or copied on first touch, but their
    total size is negligible.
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
        jsonl_path: str,
        target_quantities: Optional[List[str]] = None,
        laser_key: str = "LPOWER",
        target_key: str = "TARGET",
        include_shot_name: bool = True,
        return_all_columns: bool = False,
        max_rows: Optional[int] = None,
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
        self.max_rows = None if max_rows is None else int(max_rows)

        if not Path(self.jsonl_path).exists():
            raise FileNotFoundError(self.jsonl_path)

        self._columns: Dict[str, torch.Tensor] = {}
        self._shot_names: List[str] = []
        self._n = 0
        self._load()

    @staticmethod
    def _as_float_tensor(value: Any) -> torch.Tensor:
        array = np.asarray(value)
        if array.ndim == 0:
            return torch.tensor(float(array), dtype=torch.float32)
        if array.ndim == 2 and array.shape[0] == 1:
            array = array.reshape(-1)
        elif array.ndim > 1:
            array = array.reshape(-1)
        return torch.as_tensor(array, dtype=torch.float32)

    def _load(self) -> None:
        buf: Dict[str, List[np.ndarray]] = {}
        shot_names: List[str] = []

        def _collect(key: str, vector: torch.Tensor) -> None:
            buf.setdefault(key, []).append(vector.numpy())

        with Path(self.jsonl_path).open("r", encoding="utf-8") as handle:
            for line_idx, line in enumerate(handle):
                if self.max_rows is not None and len(shot_names) >= self.max_rows:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception as exc:
                    raise RuntimeError(f"Failed to parse jsonl at line {line_idx}") from exc

                row_idx = len(shot_names)

                if self.return_all_columns:
                    for key in self._REQUIRED_COLS:
                        if key not in obj:
                            shot = obj.get("shot_name")
                            raise KeyError(
                                f"Missing key '{key}' in jsonl row idx={row_idx}, shot_name={shot}"
                            )
                        _collect(key, self._as_float_tensor(obj[key]).reshape(-1))

                if self.laser_key in obj:
                    waveform = self._as_float_tensor(obj[self.laser_key]).reshape(-1)
                    scale = float(GLOBAL_SCALE.get(self.laser_key, 1.0) or 1.0)
                    _collect("laser_waveform", waveform / scale)

                if self.target_key in obj:
                    target_params = self._as_float_tensor(obj[self.target_key]).reshape(-1)
                    scale = float(GLOBAL_SCALE.get(self.target_key, 1.0) or 1.0)
                    _collect("target_params", target_params / scale)

                parts: List[torch.Tensor] = []
                for qty in self.target_quantities:
                    if qty in obj:
                        target = self._as_float_tensor(obj[qty])
                        scale = float(GLOBAL_SCALE.get(qty, 1.0) or 1.0)
                        parts.append(target / scale)
                output = torch.cat(parts, dim=0).reshape(-1) if parts else torch.empty((0,), dtype=torch.float32)
                _collect("output", output)

                shot_names.append(obj.get("shot_name", "") if self.include_shot_name else "")

        self._n = len(shot_names)
        self._shot_names = shot_names

        for key, arrays in buf.items():
            tensor = torch.from_numpy(np.stack(arrays, axis=0))
            tensor.share_memory_()
            self._columns[key] = tensor

        logger.info("Loaded %d rows from %s", self._n, self.jsonl_path)

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        n = self._n
        if idx < 0:
            idx = n + idx
        if idx < 0 or idx >= n:
            raise IndexError(idx)

        row: Dict[str, Any] = {key: col[idx] for key, col in self._columns.items()}
        if self.include_shot_name and self._shot_names[idx]:
            row["shot_name"] = self._shot_names[idx]
        return row
