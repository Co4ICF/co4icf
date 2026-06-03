"""
Post-process an HDF5 database produced by fort10_reader:
  - Define  new_ablation_boundary = max(ablation_boundary, MIN_BOUNDARY)
  - Recompute ablation-region mass-weighted quantities using the new boundary
  - Write new datasets into each shot (prefixed with "new_")

Original ablation_* datasets are NOT modified.

Usage:
    python scripts/h5_add_new.py                          # default path
    python scripts/h5_add_new.py --h5 path/to/fort10.h5   # custom path
    python scripts/h5_add_new.py --min-boundary 200       # custom threshold
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import h5py
import numpy as np
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_H5 = PROJECT_ROOT / "data" / "simu" / "fort10.h5"
MIN_BOUNDARY_DEFAULT = 160

NEW_KEYS = [
    "new_ablation_boundary",
    "new_ablation_boundary_radius",
    "new_boundary_ion_temperature",
    "new_ablation_mass",
    "new_ablation_mass_avg_radius",
    "new_ablation_mass_avg_velocity",
    "new_ablation_mass_avg_temperature",
    "new_ablation_mass_avg_density",
]


def _write_dataset(grp: h5py.Group, name: str, data: np.ndarray):
    if name in grp:
        del grp[name]
    grp.create_dataset(name, data=data, compression="gzip", compression_opts=6)


def process_shot(pq: h5py.Group, min_boundary: int):
    required = ["ablation_boundary", "R", "XC", "X", "V"]
    for k in required:
        if k not in pq:
            return False

    abl_boundary_raw = pq["ablation_boundary"][:].flatten().astype(np.float64)
    new_abl_boundary = np.maximum(abl_boundary_raw, float(min_boundary))

    R = pq["R"][:]
    XC = pq["XC"][:]
    X = pq["X"][:]
    V = pq["V"][:]

    n_time = min(R.shape[1], XC.shape[1], X.shape[1], V.shape[1])
    n_spatial = min(R.shape[0], XC.shape[0], X.shape[0] - 1)
    if n_time <= 1 or n_spatial <= 0:
        return False

    n_time_ablation = min(n_time, new_abl_boundary.shape[0])
    i_ablation = new_abl_boundary[:n_time_ablation].astype(np.int64)

    _write_dataset(pq, "new_ablation_boundary",
                   new_abl_boundary.astype(np.float32).reshape(1, -1))

    if "TI" in pq:
        TI = pq["TI"][:]
        n_time_ti = min(n_time_ablation, TI.shape[1])
        new_bion_temp = np.zeros(n_time_ti, dtype=np.float32)
        for t in range(n_time_ti):
            idx = min(int(i_ablation[t]), TI.shape[0] - 1)
            new_bion_temp[t] = TI[idx, t]
        _write_dataset(pq, "new_boundary_ion_temperature",
                       new_bion_temp.reshape(1, -1))

    n_time_xc = min(n_time_ablation, XC.shape[1])
    new_boundary_radius = np.zeros(n_time_xc, dtype=np.float32)
    for t in range(n_time_xc):
        idx = min(int(i_ablation[t]), XC.shape[0] - 1)
        new_boundary_radius[t] = XC[idx, t]
    _write_dataset(pq, "new_ablation_boundary_radius",
                   new_boundary_radius.reshape(1, -1))

    dx = X[1:n_spatial + 1, :n_time] - X[:n_spatial, :n_time]
    m_it = R[:n_spatial, :n_time] * 4.0 * np.pi * (XC[:n_spatial, :n_time] ** 2) * dx

    if V.shape[0] == XC.shape[0] + 1:
        v_center = 0.5 * (V[:-1, :n_time] + V[1:, :n_time])
    else:
        v_center = V[:, :n_time]
    n_spatial_v = min(n_spatial, v_center.shape[0])
    m_v = m_it[:n_spatial_v, :n_time]

    spatial_idx = np.arange(n_spatial, dtype=np.int64).reshape(-1, 1)
    ablation_mask = spatial_idx <= i_ablation[:n_time_ablation].reshape(1, -1)

    m_abl = m_it[:, :n_time_ablation] * ablation_mask
    tm_abl = np.sum(m_abl, axis=0)
    tm_abl[tm_abl == 0] = 1e-10

    x_c_abl = np.sum(m_abl * XC[:n_spatial, :n_time_ablation], axis=0) / tm_abl
    _write_dataset(pq, "new_ablation_mass_avg_radius",
                   x_c_abl.astype(np.float32).reshape(1, -1))

    m_v_abl = m_v[:, :n_time_ablation] * ablation_mask[:m_v.shape[0], :]
    tm_v_abl = np.sum(m_v_abl, axis=0)
    tm_v_abl[tm_v_abl == 0] = 1e-10
    v_c_abl = np.sum(m_v_abl * v_center[:m_v.shape[0], :n_time_ablation], axis=0) / tm_v_abl
    _write_dataset(pq, "new_ablation_mass_avg_velocity",
                   v_c_abl.astype(np.float32).reshape(1, -1))

    if "TI" in pq:
        TI = pq["TI"][:]
        n_spatial_ti = min(n_spatial, TI.shape[0])
        m_ti_abl = m_it[:n_spatial_ti, :n_time_ablation] * ablation_mask[:n_spatial_ti, :]
        tm_ti_abl = np.sum(m_ti_abl, axis=0)
        tm_ti_abl[tm_ti_abl == 0] = 1e-10
        t_c_abl = np.sum(m_ti_abl * TI[:n_spatial_ti, :n_time_ablation], axis=0) / tm_ti_abl
        _write_dataset(pq, "new_ablation_mass_avg_temperature",
                       t_c_abl.astype(np.float32).reshape(1, -1))

    n_spatial_rho = min(n_spatial, R.shape[0])
    m_rho_abl = m_it[:n_spatial_rho, :n_time_ablation] * ablation_mask[:n_spatial_rho, :]
    tm_rho_abl = np.sum(m_rho_abl, axis=0)
    tm_rho_abl[tm_rho_abl == 0] = 1e-10
    rho_avg_abl = np.sum(m_rho_abl * R[:n_spatial_rho, :n_time_ablation], axis=0) / tm_rho_abl
    _write_dataset(pq, "new_ablation_mass_avg_density",
                   rho_avg_abl.astype(np.float32).reshape(1, -1))

    _write_dataset(pq, "new_ablation_mass",
                   tm_abl.astype(np.float32).reshape(1, -1))

    return True


def main():
    parser = argparse.ArgumentParser(description="Add new_ablation_boundary derived quantities to H5")
    parser.add_argument("--h5", type=str, default=str(DEFAULT_H5), help="Path to fort10.h5")
    parser.add_argument("--min-boundary", type=int, default=MIN_BOUNDARY_DEFAULT,
                        help="Minimum ablation boundary index (default: 160)")
    args = parser.parse_args()

    h5_path = Path(args.h5)
    if not h5_path.exists():
        logger.error(f"H5 file not found: {h5_path}")
        sys.exit(1)

    min_boundary = args.min_boundary
    logger.info(f"H5 file: {h5_path}")
    logger.info(f"min_boundary: {min_boundary}  (new_ablation_boundary = max(ablation_boundary, {min_boundary}))")

    with h5py.File(str(h5_path), "a") as f:
        if "shots" not in f:
            logger.error("No 'shots' group in H5 file")
            sys.exit(1)

        shots = list(f["shots"].keys())
        logger.info(f"Processing {len(shots)} shots ...")

        ok = 0
        skip = 0
        already = 0
        for shot_name in tqdm(shots, desc="Adding new_ablation fields"):
            shot_grp = f["shots"][shot_name]
            # v2: flat under shot; v1: under physical_quantities/
            pq = shot_grp["physical_quantities"] if "physical_quantities" in shot_grp else shot_grp
            if "new_ablation_boundary" in pq:
                already += 1
                continue
            if process_shot(pq, min_boundary):
                ok += 1
            else:
                skip += 1

    logger.info(f"Done. Processed: {ok}, Already existed: {already}, Skipped: {skip}")
    if already > 0:
        logger.info(f"{already} shots already had new_ keys — skipped")
    logger.info(f"New keys: {NEW_KEYS}")


if __name__ == "__main__":
    main()
