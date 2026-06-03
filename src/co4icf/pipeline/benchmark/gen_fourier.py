"""Generate synthetic benchmark data via Fourier-domain noise injection."""

import argparse
from pathlib import Path

import h5py
import numpy as np

try:
    from ._common import (
        compute_target_histograms,
        copy_h5_attrs,
        ensure_output,
        project_root,
        read_shots_waves_targets,
        sample_targets,
    )
except ImportError:
    from _common import (
        compute_target_histograms,
        copy_h5_attrs,
        ensure_output,
        project_root,
        read_shots_waves_targets,
        sample_targets,
    )


def generate_fourier_benchmark(
    input_h5: str | Path,
    output_h5: str | Path,
    n_samples: int,
    noise_scale: float,
    seed: int,
    target_mode: str,
    target_bandwidth: float,
    target_hist_bins: int,
    overwrite: bool,
) -> Path:
    """Create a synthetic H5 benchmark by injecting Fourier-domain noise."""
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

    rng = np.random.default_rng(seed)

    with h5py.File(input_h5, "r") as f_in, h5py.File(output_h5, "w") as f_out:
        copy_h5_attrs(f_in, f_out)
        f_out.attrs["benchmark_type"] = "fourier_noise"
        f_out.attrs["benchmark_source_h5"] = str(input_h5.resolve())
        f_out.attrs["benchmark_samples_count"] = n_samples
        f_out.attrs["fourier_noise_scale"] = float(noise_scale)
        f_out.attrs["fourier_seed"] = seed
        f_out.attrs["fourier_target_mode"] = target_mode

        shots_out = f_out.create_group("shots")

        median_wave = np.median(np.stack(waves), axis=0).astype(np.float32)

        meta = f_out.create_group("_fourier")
        meta.create_dataset("MEDIAN_LPOWER", data=median_wave)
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
        meta.attrs["noise_scale"] = float(noise_scale)
        meta.attrs["seed"] = seed
        meta.attrs["n_samples"] = n_samples
        meta.attrs["target_mode"] = target_mode

        for i in range(n_samples):
            g = shots_out.create_group(f"gen_{i + 1:06d}")
            g.attrs["source"] = "generated"
            g.attrs["generator"] = "fourier_noise"

            if time_grid is not None:
                g.create_dataset("TIME", data=time_grid)

            g.create_dataset(
                "TARGET", data=sampled_targets[i].astype(np.float32),
            )

            base_wave = waves[rng.integers(0, len(waves))].astype(np.float64)
            D = base_wave.shape[0]

            base_fft = np.fft.rfft(base_wave, n=D)
            exp_decay = np.exp(-np.arange(len(base_fft)) / 15)

            noise = (
                rng.normal(-1, 1, size=base_fft.shape)
                + 1j * rng.normal(-1, 1, size=base_fft.shape)
            )
            noisy_fft = base_fft + noise * 50 * exp_decay
            noisy_wave = np.clip(
                np.fft.irfft(noisy_fft, n=D).astype(np.float32), 0.0, None,
            )

            g.create_dataset("LPOWER", data=noisy_wave)

    return output_h5


def main() -> None:
    root = project_root()
    parser = argparse.ArgumentParser(description="Generate Fourier-noise benchmark")
    parser.add_argument("--input", default=str(root / "data" / "real" / "exp_raw_0.75.h5"))
    parser.add_argument("--output", default=str(root / "data" / "real" / "fourier.h5"))
    parser.add_argument("--n-samples", type=int, default=10_000)
    parser.add_argument("--noise-scale", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--target-mode", choices=["kde", "median", "random", "zeros"], default="kde",
    )
    parser.add_argument("--target-bandwidth", type=float, default=0.0)
    parser.add_argument("--target-hist-bins", type=int, default=50)
    parser.add_argument("--overwrite", action="store_true", default=True)
    args = parser.parse_args()

    output = Path(args.output)
    output = output.with_name(f"{output.stem}_n{args.noise_scale}.h5")

    print(generate_fourier_benchmark(
        input_h5=args.input,
        output_h5=output,
        n_samples=args.n_samples,
        noise_scale=args.noise_scale,
        seed=args.seed,
        target_mode=args.target_mode,
        target_bandwidth=args.target_bandwidth,
        target_hist_bins=args.target_hist_bins,
        overwrite=args.overwrite,
    ))


if __name__ == "__main__":
    main()
