"""Generate synthetic benchmark data via PCA decomposition + Gaussian noise."""

import argparse
from pathlib import Path

import h5py
import numpy as np

try:
    from ._common import (
        compute_target_histograms,
        copy_h5_attrs,
        ensure_output,
        estimate_kde_bandwidth,
        project_root,
        read_shots_waves_targets,
        sample_targets,
    )
except ImportError:
    from _common import (
        compute_target_histograms,
        copy_h5_attrs,
        ensure_output,
        estimate_kde_bandwidth,
        project_root,
        read_shots_waves_targets,
        sample_targets,
    )


# ---------------------------------------------------------------------------
# PCA helpers (specific to this generator)
# ---------------------------------------------------------------------------

def _pca_fit(
    X: np.ndarray, n_components: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit PCA via SVD; return ``(mean, components, score_variance)``."""
    X = np.asarray(X, dtype=np.float64)
    mean = X.mean(axis=0)
    U, S, Vt = np.linalg.svd(X - mean, full_matrices=False)
    k = min(int(n_components), Vt.shape[0])
    components = Vt[:k].astype(np.float64)
    scores = (X - mean) @ components.T
    return mean, components, scores.var(axis=0, ddof=1).astype(np.float64)


def _pca_sample(
    mean: np.ndarray,
    components: np.ndarray,
    var: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample waveforms from the fitted PCA model (Gaussian scores)."""
    k = components.shape[0]
    z = rng.normal(0.0, 1.0, size=(n_samples, k))
    return ((z * np.sqrt(var[None, :])) @ components + mean[None, :]).astype(np.float32)


def _pca_scores(
    X: np.ndarray, mean: np.ndarray, components: np.ndarray,
) -> np.ndarray:
    """Project *X* onto PCA components to obtain scores."""
    X = np.asarray(X, dtype=np.float64)
    return ((X - mean.reshape(1, -1)) @ components.T).astype(np.float64)


def _sample_scores_kde(
    scores: np.ndarray,
    n_samples: int,
    seed: int,
    bandwidth: float,
    max_attempts: int = 20,
) -> tuple[np.ndarray, float]:
    """Draw *n_samples* PCA-score vectors via Gaussian KDE with rejection."""
    from sklearn.neighbors import KernelDensity

    X = np.asarray(scores, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError("scores must be (N, k)")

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
        raise ValueError("KDE produced non-finite score samples")
    return samples, bw


# ---------------------------------------------------------------------------
# Main generation routine
# ---------------------------------------------------------------------------

def generate_pca_benchmark(
    input_h5: str | Path,
    output_h5: str | Path,
    n_samples: int,
    n_components: int,
    extra_noise_std: float,
    seed: int,
    score_mode: str,
    score_bandwidth: float,
    target_mode: str,
    target_bandwidth: float,
    target_hist_bins: int,
    overwrite: bool,
) -> Path:
    """Create a synthetic H5 benchmark via PCA decomposition + noise."""
    input_h5 = Path(input_h5)
    output_h5 = ensure_output(output_h5, overwrite)

    if n_samples <= 0:
        raise ValueError("n_samples must be > 0")

    with h5py.File(input_h5, "r") as f_in:
        waves, targets_mat, time_grid = read_shots_waves_targets(f_in)

    sampled_targets, used_bw = sample_targets(
        targets_mat, n_samples, seed, target_mode, target_bandwidth,
    )
    hist = compute_target_histograms(targets_mat, sampled_targets, target_hist_bins)

    X = np.stack(waves, axis=0)
    mean, components, var = _pca_fit(X, n_components)

    score_mode = str(score_mode).lower()
    if score_mode not in {"gaussian", "kde"}:
        raise ValueError("score_mode must be gaussian or kde")

    rng = np.random.default_rng(seed)

    if score_mode == "gaussian":
        Y = _pca_sample(mean, components, var, n_samples, rng)
        score_used_bw = 0.0
    else:
        scores_in = _pca_scores(X, mean, components)
        if scores_in.shape[0] < 10:
            raise ValueError("Not enough samples for score KDE (need >= 10)")
        sampled_scores, score_used_bw = _sample_scores_kde(
            scores_in, n_samples, seed, float(score_bandwidth),
        )
        Y = (
            sampled_scores.astype(np.float64) @ components + mean[None, :]
        ).astype(np.float32)

    if extra_noise_std > 0:
        Y += rng.normal(0.0, extra_noise_std, size=Y.shape).astype(np.float32)

    Y = np.clip(Y, 0.0, None)

    bench_type = "pca_gaussian" if score_mode == "gaussian" else "pca_score_kde"

    with h5py.File(input_h5, "r") as f_in, h5py.File(output_h5, "w") as f_out:
        copy_h5_attrs(f_in, f_out)
        f_out.attrs["benchmark_type"] = bench_type
        f_out.attrs["benchmark_source_h5"] = str(input_h5.resolve())
        f_out.attrs["benchmark_samples_count"] = n_samples
        f_out.attrs["pca_components"] = int(components.shape[0])
        f_out.attrs["pca_extra_noise_std"] = float(extra_noise_std)
        f_out.attrs["pca_seed"] = seed
        f_out.attrs["pca_score_mode"] = score_mode
        f_out.attrs["pca_score_bandwidth"] = float(
            score_used_bw if score_mode == "kde" else score_bandwidth,
        )
        f_out.attrs["pca_target_mode"] = target_mode

        shots_out = f_out.create_group("shots")

        meta = f_out.create_group("_pca")
        meta.create_dataset("MEAN_LPOWER", data=mean.astype(np.float32))
        meta.create_dataset("COMPONENTS", data=components.astype(np.float32))
        meta.create_dataset("SCORE_VAR", data=var.astype(np.float32))
        meta.attrs["score_mode"] = score_mode
        meta.attrs["score_bandwidth"] = float(
            score_used_bw if score_mode == "kde" else score_bandwidth,
        )
        if time_grid is not None:
            meta.create_dataset("TIME", data=time_grid)
        if target_mode in {"kde", "median", "zeros"}:
            meta.create_dataset(
                "BASE_TARGET", data=sampled_targets[0].astype(np.float32),
            )
        if target_mode == "kde":
            meta.attrs["target_kde_bandwidth"] = float(used_bw)
        if hist is not None:
            edges, d_in, d_gen = hist
            meta.create_dataset("TARGET_HIST_EDGES", data=edges)
            meta.create_dataset("TARGET_HIST_DENSITY_IN", data=d_in)
            meta.create_dataset("TARGET_HIST_DENSITY_GEN", data=d_gen)
            meta.attrs["target_hist_bins"] = target_hist_bins
        meta.attrs["n_samples"] = n_samples
        meta.attrs["n_components"] = int(components.shape[0])
        meta.attrs["extra_noise_std"] = float(extra_noise_std)
        meta.attrs["seed"] = seed
        meta.attrs["target_mode"] = target_mode

        for i in range(n_samples):
            g = shots_out.create_group(f"gen_{i + 1:06d}")
            g.attrs["source"] = "generated"
            g.attrs["generator"] = bench_type

            if time_grid is not None:
                g.create_dataset("TIME", data=time_grid)

            g.create_dataset(
                "TARGET", data=sampled_targets[i].astype(np.float32),
            )
            g.create_dataset("LPOWER", data=Y[i])

    return output_h5


def main() -> None:
    root = project_root()
    parser = argparse.ArgumentParser(description="Generate PCA-noise benchmark")
    parser.add_argument("--input", default=str(root / "data" / "real" / "exp_raw_0.75.h5"))
    parser.add_argument("--output", default=str(root / "data" / "real" / "pca_100000.h5"))
    parser.add_argument("--n-samples", type=int, default=100000)
    parser.add_argument("--n-components", type=int, default=20)
    parser.add_argument("--extra-noise-std", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--score-mode", choices=["gaussian", "kde"], default="gaussian")
    parser.add_argument("--score-bandwidth", type=float, default=10.0)
    parser.add_argument(
        "--target-mode", choices=["kde", "median", "random", "zeros"], default="kde",
    )
    parser.add_argument("--target-bandwidth", type=float, default=0.0)
    parser.add_argument("--target-hist-bins", type=int, default=50)
    parser.add_argument("--overwrite", action="store_true", default=True)
    args = parser.parse_args()

    output = Path(args.output)
    output = output.with_name(
        f"{output.stem}_nc{args.n_components}_nn{args.extra_noise_std}.h5",
    )

    print(generate_pca_benchmark(
        input_h5=args.input,
        output_h5=output,
        n_samples=args.n_samples,
        n_components=args.n_components,
        extra_noise_std=args.extra_noise_std,
        seed=args.seed,
        score_mode=args.score_mode,
        score_bandwidth=args.score_bandwidth,
        target_mode=args.target_mode,
        target_bandwidth=args.target_bandwidth,
        target_hist_bins=args.target_hist_bins,
        overwrite=args.overwrite,
    ))


if __name__ == "__main__":
    main()
