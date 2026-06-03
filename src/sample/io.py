"""H5 I/O utilities for the sampling pipeline.

No dependency on ``scripts.raw2real`` — all paths are explicit parameters.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime
from typing import Any

import h5py
import numpy as np

logger = logging.getLogger(__name__)


def load_h5(
    path: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Read an experiment H5 file produced by ``raw2real``.

    Returns
    -------
    time_intervals : (N, D) float32
    waveforms : (N, D) float32
    targets : (N, 3) float32
    keys : list[str]  — shot keys in sorted order
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data file not found: {path}")

    with h5py.File(path, "r") as f:
        shots_grp = f["shots"] if "shots" in f else f
        keys = sorted(shots_grp.keys())
        if not keys:
            raise ValueError("No shot data found in the file")

        first = shots_grp[keys[0]]
        D = int(np.asarray(first["TIME"][...]).shape[0])

        time_intervals = np.zeros((len(keys), D), dtype=np.float32)
        waveforms = np.zeros((len(keys), D), dtype=np.float32)
        targets = np.zeros((len(keys), 3), dtype=np.float32)

        for i, k in enumerate(keys):
            grp = shots_grp[k]
            t = np.asarray(grp["TIME"][...], dtype=np.float64)
            w = np.asarray(grp["LPOWER"][...], dtype=np.float64)
            tgt = np.asarray(grp["TARGET"][...], dtype=np.float64).ravel()

            dt = np.zeros_like(t)
            if t.size > 1:
                dt[1:] = t[1:] - t[:-1]

            time_intervals[i] = dt.astype(np.float32)
            waveforms[i] = w.astype(np.float32)
            targets[i] = tgt[:3].astype(np.float32)

    logger.info(f"Loaded {len(keys)} shots from {path}  (D={D})")
    return time_intervals, waveforms, targets, keys


def save_h5(
    path: str,
    waveforms: np.ndarray,
    targets: np.ndarray,
    time_grid: np.ndarray,
    *,
    sampler_type: str = "",
    sampler_config: dict[str, Any] | None = None,
    save_mode: str = "overwrite",
) -> str:
    """Write generated samples into an H5 file.

    Parameters
    ----------
    path : str
        Output file path.  For ``save_mode='new'`` a timestamped file is
        created in the same directory.
    waveforms : (N, D)
    targets : (N, 3)
    time_grid : (D,)
    save_mode : ``'overwrite'`` | ``'append'`` | ``'new'``

    Returns
    -------
    str — the path that was actually written to.
    """
    if save_mode == "new":
        base, ext = os.path.splitext(path)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = f"{base}_{ts}{ext}"

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    n = waveforms.shape[0]

    file_mode = "w" if save_mode == "new" else "a"
    with h5py.File(path, file_mode) as f:
        shots_grp = f.require_group("shots")

        if save_mode == "overwrite":
            for k in list(shots_grp.keys()):
                if str(shots_grp[k].attrs.get("source", "")) == "generated":
                    del shots_grp[k]

        max_id = 0
        if save_mode == "append":
            for k in shots_grp.keys():
                if k.startswith("gen_"):
                    try:
                        max_id = max(max_id, int(k.split("_", 1)[1]))
                    except Exception:
                        continue

        for i in range(n):
            key = f"gen_{max_id + i + 1:06d}"
            grp = shots_grp.create_group(key)
            grp.create_dataset("TIME", data=time_grid.astype(np.float32))
            grp.create_dataset("LPOWER", data=waveforms[i].astype(np.float32))
            grp.create_dataset("TARGET", data=targets[i].astype(np.float32))
            grp.attrs["source"] = "generated"
            if sampler_type:
                grp.attrs["sampler_type"] = sampler_type

        f.attrs["sampler_type"] = sampler_type
        f.attrs["generation_timestamp"] = datetime.now().isoformat()
        f.attrs["generation_samples_count"] = n
        if sampler_config is not None:
            import json
            try:
                f.attrs["sampler_config"] = json.dumps(sampler_config, ensure_ascii=False)
            except Exception:
                pass

    logger.info(f"Saved {n} generated samples to {path}  (mode={save_mode})")
    return path
