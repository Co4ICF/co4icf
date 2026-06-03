import os
import logging
import json
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split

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

    # Columns that must be present when return_all_columns=True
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

        if not os.path.exists(self.jsonl_path):
            raise FileNotFoundError(self.jsonl_path)

        # Columnar storage: Dict[field_name -> Tensor(N, D)] in shared memory.
        # String column stored separately.
        self._columns: Dict[str, torch.Tensor] = {}
        self._shot_names: List[str] = []
        self._n: int = 0
        self._load()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _as_float_tensor(v: Any) -> torch.Tensor:
        a = np.asarray(v)
        if a.ndim == 0:
            return torch.tensor(float(a), dtype=torch.float32)
        if a.ndim == 2 and a.shape[0] == 1:
            a = a.reshape(-1)
        elif a.ndim > 1:
            a = a.reshape(-1)
        return torch.as_tensor(a, dtype=torch.float32)

    def _load(self) -> None:
        """
        Read the entire jsonl file once.

        First pass: collect all rows as lists of 1-D numpy arrays.
        Second pass: stack into 2-D tensors and move to shared memory.
        This avoids per-row Python object overhead at __getitem__ time.
        """
        # Accumulate rows as lists of 1-D float32 numpy arrays
        buf: Dict[str, List[np.ndarray]] = {}
        shot_names: List[str] = []

        def _collect(key: str, vec: torch.Tensor) -> None:
            arr = vec.numpy()  # already float32, no copy
            if key not in buf:
                buf[key] = []
            buf[key].append(arr)

        with open(self.jsonl_path, "r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f):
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
                    for k in self._REQUIRED_COLS:
                        if k not in obj:
                            shot = obj.get("shot_name", None)
                            raise KeyError(
                                f"Missing key '{k}' in jsonl row idx={row_idx}, shot_name={shot}"
                            )
                        _collect(k, self._as_float_tensor(obj[k]).reshape(-1))

                if self.laser_key in obj:
                    lw = self._as_float_tensor(obj[self.laser_key]).reshape(-1)
                    s = float(GLOBAL_SCALE.get(self.laser_key, 1.0) or 1.0)
                    _collect("laser_waveform", lw / s)

                if self.target_key in obj:
                    tp = self._as_float_tensor(obj[self.target_key]).reshape(-1)
                    s = float(GLOBAL_SCALE.get(self.target_key, 1.0) or 1.0)
                    _collect("target_params", tp / s)

                parts: List[torch.Tensor] = []
                for qty in self.target_quantities:
                    if qty in obj:
                        t = self._as_float_tensor(obj[qty])
                        s = float(GLOBAL_SCALE.get(qty, 1.0) or 1.0)
                        parts.append(t / s)
                output = (
                    torch.cat(parts, dim=0).reshape(-1)
                    if parts
                    else torch.empty((0,), dtype=torch.float32)
                )
                _collect("output", output)

                shot_names.append(obj.get("shot_name", "") if self.include_shot_name else "")

        self._n = len(shot_names)
        self._shot_names = shot_names

        # Stack lists → 2-D tensors and move to shared memory so that
        # DataLoader worker processes do not trigger copy-on-write page faults.
        for key, arrays in buf.items():
            t = torch.from_numpy(np.stack(arrays, axis=0))  # (N, D), float32
            t.share_memory_()
            self._columns[key] = t

        logger.info("Loaded %d rows from %s", self._n, self.jsonl_path)

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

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


if __name__ == "__main__":
    from torch.utils.data import DataLoader

    ds = JsonlDataset("data/simu/5000.jsonl", return_all_columns=True)
    dl = DataLoader(ds, batch_size=4, shuffle=True, num_workers=0)

    batch = next(iter(dl))
    for key, value in batch.items():
        print(key, len(value))
        # print(key, value.shape if type(value) == torch.Tensor else value)
    # batch["laser_waveform"], batch["target_params"], batch["output"]