"""Shared utilities for the benchmark package."""

from pathlib import Path

import numpy as np


def project_root() -> Path:
    """Return the project root (two levels above ``src/benchmark/``)."""
    return Path(__file__).resolve().parents[2]


def copy_h5_attrs(src, dst) -> None:
    """Copy every HDF5 attribute from *src* to *dst*."""
    for key, val in src.attrs.items():
        dst.attrs[key] = val


def tqdm_iter(iterable, **kwargs):
    """Thin wrapper: use *tqdm* if installed, otherwise pass through."""
    try:
        from tqdm import tqdm
        return tqdm(iterable, **kwargs)
    except ImportError:
        return iterable


def require_pyarrow():
    """Import and return ``(pyarrow, pyarrow.parquet)``; raise if absent."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
        return pa, pq
    except ImportError as exc:
        raise RuntimeError(
            "pyarrow is required.  Install with:  pip install pyarrow"
        ) from exc


def ensure_output(path: str | Path, overwrite: bool) -> Path:
    """Validate an output path: remove if *overwrite*, else raise; create parents."""
    path = Path(path)
    if path.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output already exists: {path}  (use --overwrite)"
            )
        path.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


# ---------------------------------------------------------------------------
# KDE / target-sampling helpers (shared by gen_fourier & gen_pca_noise)
# ---------------------------------------------------------------------------

def estimate_kde_bandwidth(X: np.ndarray) -> float:
    """Scott's-rule bandwidth for Gaussian KDE."""
    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape
    if n < 2:
        return 1.0
    std = max(float(np.mean(np.std(X, axis=0, ddof=1))), 1e-6)
    return float(std * n ** (-1.0 / (d + 4.0)))


def sample_targets_kde(
    targets: np.ndarray,
    n_samples: int,
    seed: int,
    bandwidth: float,
    max_attempts: int = 20,
) -> tuple[np.ndarray, float]:
    """Draw *n_samples* TARGET vectors via Gaussian KDE with rejection."""
    from sklearn.neighbors import KernelDensity

    X = np.asarray(targets, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != 3:
        raise ValueError("targets must be (N, 3)")

    bw = float(bandwidth) if float(bandwidth) > 0 else estimate_kde_bandwidth(X)
    kde = KernelDensity(kernel="gaussian", bandwidth=bw).fit(X)

    rs = np.random.RandomState(int(seed))
    samples = kde.sample(int(n_samples), random_state=rs)

    for _ in range(int(max_attempts)):
        bad = ~np.all(np.isfinite(samples), axis=1)
        if not np.any(bad):
            break
        samples[bad] = kde.sample(int(np.sum(bad)), random_state=rs)

    samples = np.asarray(samples, dtype=np.float32)
    if np.any(~np.isfinite(samples)):
        raise ValueError("KDE produced non-finite samples")
    return samples, bw


def sample_targets(
    targets_mat: np.ndarray,
    n_samples: int,
    seed: int,
    target_mode: str,
    target_bandwidth: float,
) -> tuple[np.ndarray, float]:
    """Dispatch TARGET sampling by *target_mode* (kde / median / random / zeros)."""
    if target_mode == "kde":
        if targets_mat.shape[0] < 10:
            raise ValueError("Not enough TARGET samples for KDE (need >= 10)")
        return sample_targets_kde(
            targets_mat, n_samples, seed, float(target_bandwidth),
        )

    if target_mode == "median":
        base = (
            np.median(targets_mat, axis=0).astype(np.float32)
            if targets_mat.size else np.zeros(3, dtype=np.float32)
        )
        return np.repeat(base[None, :], n_samples, axis=0), 0.0

    if target_mode == "zeros":
        base = np.zeros(3, dtype=np.float32)
        return np.repeat(base[None, :], n_samples, axis=0), 0.0

    if target_mode == "random":
        if targets_mat.shape[0] == 0:
            base = np.zeros(3, dtype=np.float32)
            return np.repeat(base[None, :], n_samples, axis=0), 0.0
        idx = np.random.default_rng(seed).integers(
            0, targets_mat.shape[0], size=n_samples,
        )
        return targets_mat[idx], 0.0

    raise ValueError(
        f"target_mode must be kde / median / random / zeros (got {target_mode!r})"
    )


def compute_target_histograms(
    targets_in: np.ndarray,
    targets_gen: np.ndarray,
    n_bins: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Per-dimension histograms comparing input vs generated targets.

    Returns ``(edges, density_in, density_gen)`` or *None* when no input targets.
    """
    if targets_in.shape[0] == 0:
        return None

    n_bins = int(n_bins)
    if n_bins <= 1:
        raise ValueError("n_bins must be > 1")

    edges = np.zeros((3, n_bins + 1), dtype=np.float32)
    d_in = np.zeros((3, n_bins), dtype=np.float32)
    d_gen = np.zeros((3, n_bins), dtype=np.float32)

    for j in range(3):
        v_in = targets_in[:, j].astype(np.float64)
        v_gen = targets_gen[:, j].astype(np.float64)
        lo = float(np.min(np.concatenate([v_in, v_gen])))
        hi = float(np.max(np.concatenate([v_in, v_gen])))
        if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
            lo, hi = 0.0, 1.0
        e = np.linspace(lo, hi, n_bins + 1, dtype=np.float64)
        d_in[j] = np.histogram(v_in, bins=e, density=True)[0].astype(np.float32)
        d_gen[j] = np.histogram(v_gen, bins=e, density=True)[0].astype(np.float32)
        edges[j] = e.astype(np.float32)

    return edges, d_in, d_gen


def read_shots_waves_targets(
    f_in,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray | None]:
    """Read LPOWER waveforms and TARGET vectors from an open H5 file.

    Handles both v1 (with ``physical_quantities/`` sub-group) and v2 (flat)
    schema layouts transparently.

    Returns ``(waves, targets_mat, time_grid)``.
    """
    shots = f_in["shots"]
    keys = list(shots.keys())
    if not keys:
        raise ValueError("No shots found in input H5")

    waves: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    time_grid: np.ndarray | None = None

    for k in keys:
        shot = shots[k]
        # v1 simu: data is under physical_quantities/
        grp = shot["physical_quantities"] if "physical_quantities" in shot else shot
        if "LPOWER" not in grp:
            continue
        if time_grid is None and "TIME" in grp:
            time_grid = np.asarray(grp["TIME"][...], dtype=np.float32).reshape(-1)
        waves.append(
            np.asarray(grp["LPOWER"][...], dtype=np.float32).reshape(-1)
        )
        if "TARGET" in grp:
            t = np.asarray(grp["TARGET"][...], dtype=np.float32).reshape(-1)
            if t.size >= 3 and np.all(np.isfinite(t[:3])):
                targets.append(t[:3])

    if not waves:
        raise ValueError("No LPOWER found in input H5")

    targets_mat = (
        np.stack(targets, axis=0).astype(np.float32)
        if targets else np.zeros((0, 3), dtype=np.float32)
    )
    return waves, targets_mat, time_grid
