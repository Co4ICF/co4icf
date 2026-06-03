"""Parse raw experiment CSVs into a unified HDF5 database.

All paths and parameters are supplied explicitly — nothing is hard-coded.
The default config is read from ``configs/raw2real.yaml`` (project root),
but any YAML file can be passed via ``--config``.

Performance notes:
- Target CSV is read once and cached per invocation.
- Waveform interpolation grid is built once per invocation.
- filter_h5 copies groups in batch.
- Plotting uses the non-interactive Agg backend and is always saved to disk.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration dataclass
# ---------------------------------------------------------------------------

@dataclass
class Raw2RealConfig:
    waveform_dir: Path
    target_file: Path
    h5_file: Path
    plot_dir: Path
    time_start: float
    time_end: float
    time_interval: float
    power_scale: float
    time_precision: int
    noise_threshold: float

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Raw2RealConfig":
        with open(path) as fh:
            raw = yaml.safe_load(fh)
        inp = raw["input"]
        out = raw["output"]
        par = raw["params"]
        return cls(
            waveform_dir=Path(inp["waveform_dir"]),
            target_file=Path(inp["target_file"]),
            h5_file=Path(out["h5_file"]),
            plot_dir=Path(out["plot_dir"]),
            time_start=float(par["time_start"]),
            time_end=float(par["time_end"]),
            time_interval=float(par["time_interval"]),
            power_scale=float(par["power_scale"]),
            time_precision=int(par["time_precision"]),
            noise_threshold=float(par["noise_threshold"]),
        )


# ---------------------------------------------------------------------------
# Pure functions — no global state
# ---------------------------------------------------------------------------

def build_time_grid(cfg: Raw2RealConfig) -> np.ndarray:
    return np.arange(cfg.time_start, cfg.time_end, cfg.time_interval, dtype=np.float64)


def parse_wave_csv(csv_path: Path, time_grid: np.ndarray, cfg: Raw2RealConfig) -> np.ndarray:
    """Interpolate a single waveform CSV onto *time_grid*. Returns float32 array."""
    data = pd.read_csv(csv_path)
    time = np.round(data["Time(ns)"].to_numpy(dtype=np.float64), cfg.time_precision)
    power = data["Power(TW)"].to_numpy(dtype=np.float64) * cfg.power_scale

    order = np.argsort(time)
    interp = np.interp(time_grid, time[order], power[order], left=0.0, right=0.0)
    np.clip(interp, 0.0, None, out=interp)
    return interp.astype(np.float32)


def build_target_cache(target_file: Path) -> dict[str, np.ndarray]:
    """Read target CSV once. Returns ``{shot_num_str: np.array([dt_ice, cd_avg, chcl_avg])}`` in cm."""
    df = pd.read_csv(target_file)
    df.iloc[:, 1:] = df.iloc[:, 1:].apply(pd.to_numeric, errors="coerce")

    cache: dict[str, np.ndarray] = {}
    for _, row in df.iterrows():
        shot = str(int(row.iloc[0]))
        vals = [float(row.iloc[i]) for i in range(1, 9)]
        upper_chcl, upper_al, upper_cd, lower_chcl, lower_al, lower_cd, _cone_gap, shell_gap = vals
        chcl_avg = (upper_chcl + lower_chcl) / 2
        cd_avg = (upper_cd + lower_cd) / 2
        dt_ice = (shell_gap - upper_chcl - lower_chcl - upper_al - lower_al - upper_cd - lower_cd) / 2
        cache[shot] = np.array([dt_ice, cd_avg, chcl_avg], dtype=np.float64) * 1e-4
    return cache


# ---------------------------------------------------------------------------
# H5 filter
# ---------------------------------------------------------------------------

def filter_h5(
    h5_path: Path,
    noise_threshold: float,
    output_path: Path,
    plot_dir: Path,
) -> None:
    """Keep the cleanest *noise_threshold* fraction of shots; write to *output_path*."""
    logger.warning("Filtering H5 with noise threshold %.2f", noise_threshold)

    with h5py.File(h5_path, "r") as f:
        if "_noise" not in f:
            logger.warning("No _noise group in H5 (0 shots saved?) — skipping filter")
            return

        shots_grp = f["shots"] if "shots" in f else f
        noise_grp = f["_noise"]

        keys = np.array([
            k.decode() if isinstance(k, bytes) else str(k)
            for k in noise_grp["KEYS"][...]
        ])
        scores = noise_grp["NOISE_SCORE"][...]
        order = np.argsort(scores)
        keep_n = int(len(order) * noise_threshold)
        candidate_keys = keys[order[:keep_n]]

        filtered_keys: list[str] = []
        for k in candidate_keys:
            if k not in shots_grp:
                continue
            target = np.asarray(shots_grp[k]["TARGET"][...], dtype=np.float32).ravel()
            if target.size < 1 or not np.isfinite(target[0]) or target[0] <= 0.03:
                continue
            filtered_keys.append(k)

        with h5py.File(output_path, "w") as f_out:
            if "schema" in f:
                f.copy(f["schema"], f_out, name="schema")
            shots_out = f_out.create_group("shots")
            for k in filtered_keys:
                f.copy(shots_grp[k], shots_out, name=k)
            f_out.attrs["source_h5"] = str(h5_path)
            f_out.attrs["noise_threshold"] = float(noise_threshold)
            f_out.attrs["n_input_shots"] = len(list(shots_grp.keys()))
            f_out.attrs["n_noise_candidates"] = keep_n
            f_out.attrs["n_output_shots"] = len(filtered_keys)

    logger.warning("Filtered %d shots → %s", len(filtered_keys), output_path)
    _save_filter_plot(h5_path, filtered_keys, noise_threshold, plot_dir)


def _save_filter_plot(
    h5_path: Path,
    filtered_keys: list[str],
    noise_threshold: float,
    plot_dir: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with h5py.File(h5_path, "r") as f:
        shots_grp = f["shots"] if "shots" in f else f
        fig, ax = plt.subplots(figsize=(16, 9))
        for k in filtered_keys:
            t = np.asarray(shots_grp[k]["TIME"][...])
            w = np.asarray(shots_grp[k]["LPOWER"][...])
            ax.plot(t, w, alpha=0.2)
        ax.set(xlabel="time (ns)", ylabel="power (TW)", title=f"{len(filtered_keys)} waves")
        ax.grid(True, alpha=0.2)

    plot_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(plot_dir / f"exp_{noise_threshold * 100:.2f}.png"), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def raw2real(cfg: Raw2RealConfig) -> None:
    logger.warning("Parsing experiment data from %s", cfg.waveform_dir)

    target_cache = build_target_cache(cfg.target_file)
    shot_set = set(target_cache.keys())

    time_grid = build_time_grid(cfg)
    time_grid_f32 = time_grid.astype(np.float32)

    cfg.h5_file.parent.mkdir(parents=True, exist_ok=True)

    pattern = re.compile(r"(\d+)-(\d+)(up|down)\.csv", re.IGNORECASE)
    filenames = sorted(f for f in os.listdir(cfg.waveform_dir) if f.lower().endswith(".csv"))

    saved_keys: list[str] = []
    saved_waves: list[np.ndarray] = []

    with h5py.File(cfg.h5_file, "w") as f:
        # ── Write schema/ group (v2) ──────────────────────────────────
        from src.co4icf.pipeline.schema import SCHEMA_VERSION, QUANTITY_DEFS

        schema_grp = f.create_group("schema")
        schema_grp.attrs["version"] = SCHEMA_VERSION

        for qname in ("TIME", "LPOWER", "TARGET"):
            qdef = QUANTITY_DEFS[qname]
            q_grp = schema_grp.create_group(qname)
            q_grp.attrs["type"] = qdef.shape_rule.value
            q_grp.attrs["unit"] = qdef.unit
            q_grp.attrs["description"] = qdef.description

        f.attrs["schema_version"] = SCHEMA_VERSION

        shots_grp = f.create_group("shots")

        for filename in filenames:
            m = pattern.match(filename)
            if m is None:
                continue

            shot_num = m.group(1)
            if shot_num not in shot_set:
                continue

            target_params = target_cache.get(shot_num)
            if target_params is None:
                continue

            wave_arr = parse_wave_csv(cfg.waveform_dir / filename, time_grid, cfg)

            key = filename.removesuffix(".csv")
            grp = shots_grp.create_group(key)

            dt = grp.create_dataset("TIME", data=time_grid_f32)
            dw = grp.create_dataset("LPOWER", data=wave_arr)
            dp = grp.create_dataset("TARGET", data=target_params.astype(np.float32))

            dt.attrs["unit"] = "ns"
            dw.attrs["unit"] = "TW"
            dp.attrs["unit"] = "cm"
            grp.attrs["shot_num"] = shot_num
            grp.attrs["channel"] = f"{m.group(2)}{m.group(3).lower()}"

            saved_keys.append(key)
            saved_waves.append(wave_arr)

        logger.warning("Found %d CSV files, saved %d groups", len(filenames), len(saved_keys))

        if saved_waves:
            waves_mat = np.stack(saved_waves)           # (N, T)
            median_wave = np.median(waves_mat, axis=0)  # (T,)
            abs_diff = np.abs(waves_mat - median_wave)
            noise_per_time = abs_diff.sum(axis=0)       # (T,)
            noise_per_shot = abs_diff.sum(axis=1)       # (N,)

            ng = f.create_group("_noise")
            ng.create_dataset("TIME", data=time_grid_f32).attrs["unit"] = "ns"
            ng.create_dataset("MEDIAN_LPOWER", data=median_wave.astype(np.float32)).attrs["unit"] = "TW"
            ng.create_dataset("TIME_NOISE", data=noise_per_time.astype(np.float32)).attrs["unit"] = "TW"
            ng.create_dataset("KEYS", data=np.array(saved_keys, dtype="S64"))
            ng.create_dataset("NOISE_SCORE", data=noise_per_shot.astype(np.float32)).attrs["unit"] = "TW"

            for k, s in zip(saved_keys, noise_per_shot):
                shots_grp[k].attrs["noise_score"] = float(s)

    logger.warning("Saved H5: %s", cfg.h5_file)

    filtered_h5 = cfg.h5_file.with_name(
        cfg.h5_file.stem + f"_{cfg.noise_threshold:.2f}.h5"
    )
    filter_h5(cfg.h5_file, cfg.noise_threshold, filtered_h5, cfg.plot_dir)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _default_config_path() -> Path:
    return Path(__file__).with_name("raw2real.yaml")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert raw experiment CSVs to HDF5.")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to raw2real YAML config (default: configs/raw2real.yaml at project root)",
    )
    args = parser.parse_args()

    config_path = args.config or _default_config_path()
    if not config_path.exists():
        raise FileNotFoundError(
            f"Config not found: {config_path}\n"
            "Pass --config /absolute/path/to/raw2real.yaml"
        )

    cfg = Raw2RealConfig.from_yaml(config_path)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    raw2real(cfg)


if __name__ == "__main__":
    main()
