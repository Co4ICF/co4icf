"""Comprehensive VAE analysis: latent space quality, reconstruction metrics, and distribution comparison.

Evaluates:
1. Reconstruction quality (MSE, MAE, R2, Pearson, Cosine) per sample + aggregated
2. Latent space analysis: t-SNE, active units, KL per dimension
3. Latent traversals: vary one latent dimension while fixing others
4. Distribution comparison: MMD between real and generated waveforms
5. Sample quality: peak alignment, temporal structure preservation

Usage:
    python -m src.co4icf.vae.analyze --checkpoint <path>/best_model.pth [--n_samples 1000]
"""

import argparse
import csv
import logging
from pathlib import Path

import h5py
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf
from sklearn.manifold import TSNE

from src.co4icf.pipeline.schema import GLOBAL_SCALE
from src.co4icf.vae.dataset.h5dataset import DEFAULT_TIME_START, DEFAULT_TIME_STEP, DEFAULT_TIME_STOP, VAEDataset
from src.co4icf.vae.utils import build_model, load_checkpoint_weights, seed_everything

matplotlib.use("Agg")
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

LPOWER_SCALE = float(GLOBAL_SCALE.get("LPOWER", 10.0))


# ---- Helpers ----


def _time_seq(cfg) -> np.ndarray:
    t0 = float(cfg.data.get("time_start", DEFAULT_TIME_START))
    t1 = float(cfg.data.get("time_stop", DEFAULT_TIME_STOP))
    dt = float(cfg.data.get("time_step", DEFAULT_TIME_STEP))
    return np.arange(t0, t1, dt, dtype=np.float64)


def _encode_batch(model, model_name: str, x: torch.Tensor):
    """Return (z, mu, logvar) — logvar is None for SWAE."""
    if model_name in ("swae", "convswae"):
        z = model.encode(x)
        return z, None, None
    else:
        mu, logvar = model.encode(x)
        z = model.reparameterize(mu, logvar)
        return z, mu, logvar


# ---- Metrics ----


def _mse(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.mean((y - yhat) ** 2))


def _mae(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.mean(np.abs(y - yhat)))


def _r2(y: np.ndarray, yhat: np.ndarray) -> float:
    ss_res = np.sum((y - yhat) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return float(1 - ss_res / (ss_tot + 1e-12))


def _pearson(y: np.ndarray, yhat: np.ndarray) -> float:
    yc = y - y.mean()
    yhc = yhat - yhat.mean()
    num = np.sum(yc * yhc)
    den = np.sqrt(np.sum(yc**2) * np.sum(yhc**2) + 1e-12)
    return float(num / den)


def _cosine(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.dot(y, yhat) / (np.linalg.norm(y) * np.linalg.norm(yhat) + 1e-12))


METRIC_FNS = {"mse": _mse, "mae": _mae, "r2": _r2, "pearson": _pearson, "cosine": _cosine}


def _mmd_rbf(x: np.ndarray, y: np.ndarray, gamma: float | None = None) -> float:
    """Maximum Mean Discrepancy with RBF kernel between sample sets x (N, D) and y (M, D)."""
    from scipy.spatial.distance import cdist

    if gamma is None:
        gamma = 1.0 / x.shape[1]
    xx = cdist(x, x, "sqeuclidean")
    yy = cdist(y, y, "sqeuclidean")
    xy = cdist(x, y, "sqeuclidean")
    kxx = np.exp(-gamma * xx)
    kyy = np.exp(-gamma * yy)
    kxy = np.exp(-gamma * xy)
    return float(kxx.mean() + kyy.mean() - 2 * kxy.mean())


def _active_units(mu: np.ndarray, threshold: float = 1e-2) -> int:
    """Count latent dimensions where Var(mu_d) > threshold."""
    return int(np.sum(np.var(mu, axis=0) > threshold))


# ---- Plotting ----


def _plot_tsne(z_real: np.ndarray, z_prior: np.ndarray, out_path: Path, title: str = "t-SNE") -> None:
    combined = np.vstack([z_real, z_prior])
    labels = np.array(["Real"] * len(z_real) + ["Prior"] * len(z_prior))
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(combined) - 1))
    emb = tsne.fit_transform(combined)

    fig, ax = plt.subplots(figsize=(8, 6))
    for label, color in [("Real", "steelblue"), ("Prior", "coral")]:
        mask = labels == label
        ax.scatter(emb[mask, 0], emb[mask, 1], c=color, label=label, alpha=0.5, s=10)
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_latent_traversal(
    model, model_name: str, cfg, time_ns: np.ndarray, out_path: Path, n_steps: int = 11, range_val: float = 3.0
) -> None:
    """Vary each latent dimension and plot decoded waveforms."""
    latent_dim = cfg.model.latent_dim
    n_dims = min(latent_dim, 10)  # limit to 10 dims for readability
    fig, axes = plt.subplots(n_dims, 1, figsize=(12, 2.5 * n_dims), squeeze=False)

    z_base = torch.zeros(1, latent_dim, device=next(model.parameters()).device)
    vals = np.linspace(-range_val, range_val, n_steps)

    for dim in range(n_dims):
        ax = axes[dim, 0]
        for v in vals:
            z = z_base.clone()
            z[0, dim] = v
            with torch.no_grad():
                x_dec = model.decode(z).squeeze(0).cpu().numpy()
            x_dec_tw = x_dec * LPOWER_SCALE
            ax.plot(time_ns, x_dec_tw, alpha=0.7, linewidth=0.8)
        ax.set_ylabel(f"z[{dim}]")
        ax.set_title(f"Latent dim {dim} traversal")
        ax.grid(True, alpha=0.3)

    axes[-1, 0].set_xlabel("Time (ns)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_recon_comparison(
    time_ns: np.ndarray, originals: list[np.ndarray], recons: list[np.ndarray], out_path: Path, n_show: int = 5
) -> None:
    n_show = min(n_show, len(originals))
    fig, axes = plt.subplots(n_show, 1, figsize=(12, 2.5 * n_show), squeeze=False)
    for i in range(n_show):
        ax = axes[i, 0]
        ax.plot(time_ns, originals[i], label="Original", linewidth=1.2)
        ax.plot(time_ns, recons[i], label="Recon", linewidth=1.2, linestyle="--")
        ax.set_ylabel("LPOWER (TW)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    axes[-1, 0].set_xlabel("Time (ns)")
    fig.suptitle("Reconstruction comparison", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_distribution_comparison(
    time_ns: np.ndarray, real_data: np.ndarray, gen_data: np.ndarray, out_path: Path
) -> None:
    """Compare statistical profiles of real vs generated waveforms."""
    fig, axes = plt.subplots(3, 2, figsize=(12, 12))

    # Mean waveform
    ax = axes[0, 0]
    ax.plot(time_ns, real_data.mean(axis=0), label="Real mean", linewidth=1.5)
    ax.plot(time_ns, gen_data.mean(axis=0), label="Generated mean", linewidth=1.5, linestyle="--")
    ax.fill_between(
        time_ns, real_data.mean(axis=0) - real_data.std(axis=0), real_data.mean(axis=0) + real_data.std(axis=0),
        alpha=0.2, label="Real ±1σ"
    )
    ax.set_title("Mean waveform ± 1σ")
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("LPOWER (TW)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Peak value distribution
    ax = axes[0, 1]
    real_peaks = real_data.max(axis=1)
    gen_peaks = gen_data.max(axis=1)
    bins = np.linspace(0, max(real_peaks.max(), gen_peaks.max()) * 1.1, 40)
    ax.hist(real_peaks, bins=bins, alpha=0.6, label="Real", density=True)
    ax.hist(gen_peaks, bins=bins, alpha=0.6, label="Generated", density=True)
    ax.set_title("Peak LPOWER distribution")
    ax.set_xlabel("Peak LPOWER (TW)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Peak time distribution
    ax = axes[1, 0]
    real_peak_t = time_ns[np.argmax(real_data, axis=1)]
    gen_peak_t = time_ns[np.argmax(gen_data, axis=1)]
    ax.hist(real_peak_t, bins=30, alpha=0.6, label="Real", density=True)
    ax.hist(gen_peak_t, bins=30, alpha=0.6, label="Generated", density=True)
    ax.set_title("Peak time distribution")
    ax.set_xlabel("Time (ns)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Energy distribution (area under curve)
    ax = axes[1, 1]
    dt = time_ns[1] - time_ns[0] if len(time_ns) > 1 else 0.05
    real_energy = np.trapezoid(real_data, dx=dt, axis=1)
    gen_energy = np.trapezoid(gen_data, dx=dt, axis=1)
    bins = np.linspace(0, max(real_energy.max(), gen_energy.max()) * 1.1, 40)
    ax.hist(real_energy, bins=bins, alpha=0.6, label="Real", density=True)
    ax.hist(gen_energy, bins=bins, alpha=0.6, label="Generated", density=True)
    ax.set_title("Pulse energy distribution")
    ax.set_xlabel("Energy (TW·ns)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Frequency spectrum comparison
    ax = axes[2, 0]
    from scipy.fft import rfft, rfftfreq
    dt_val = time_ns[1] - time_ns[0] if len(time_ns) > 1 else 0.05
    freqs = rfftfreq(len(time_ns), d=dt_val)
    real_psds = np.abs(rfft(real_data, axis=1))**2
    gen_psds = np.abs(rfft(gen_data, axis=1))**2
    ax.semilogy(freqs[1:], real_psds.mean(axis=0)[1:], label="Real", linewidth=1.2)
    ax.semilogy(freqs[1:], gen_psds.mean(axis=0)[1:], label="Generated", linewidth=1.2, linestyle="--")
    ax.set_title("Mean power spectral density")
    ax.set_xlabel("Frequency (1/ns)")
    ax.set_ylabel("PSD")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Sample overlay
    ax = axes[2, 1]
    n_overlay = min(20, len(gen_data))
    for i in range(n_overlay):
        ax.plot(time_ns, gen_data[i], alpha=0.3, linewidth=0.5, color="coral")
    for i in range(min(5, len(real_data))):
        ax.plot(time_ns, real_data[i], alpha=0.6, linewidth=0.8, color="steelblue")
    ax.set_title("Sample waveforms (blue=real, coral=gen)")
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("LPOWER (TW)")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_kl_per_dim(kl_per_dim: np.ndarray, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(range(len(kl_per_dim)), kl_per_dim)
    ax.set_xlabel("Latent dimension")
    ax.set_ylabel("KL divergence")
    ax.set_title("KL divergence per latent dimension")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


# ---- Main analysis ----


def analyze(
    checkpoint: str,
    database: str | None = None,
    out_dir: str | None = None,
    n_gen: int = 1000,
    n_recon_show: int = 8,
    device: str | None = None,
    seed: int = 42,
) -> dict:
    seed_everything(seed)

    ckpt_path = Path(checkpoint)
    cfg_path = ckpt_path.parent / ".hydra" / "config.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config not found at {cfg_path}")
    cfg = OmegaConf.load(str(cfg_path))

    dev = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = cfg.model.name.lower()

    model = build_model(cfg.model)
    load_checkpoint_weights(model, str(ckpt_path), dev)
    model.to(dev).eval()

    output_dir = Path(out_dir) if out_dir else ckpt_path.parent / "analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    time_ns = _time_seq(cfg)
    db_path = database or cfg.data.get("database_path")
    if db_path is None:
        raise ValueError("database path required")

    dataset = VAEDataset(h5_path=str(db_path))
    total = len(dataset)
    train_size = int(cfg.dataloader.train_split * total)
    val_size = int(cfg.dataloader.val_split * total)
    _, _, test_dataset = torch.utils.data.random_split(dataset, [train_size, val_size, total - train_size - val_size])

    logger.info("Model: %s | Device: %s | Test samples: %d | Latent dim: %d", model_name, dev, len(test_dataset), cfg.model.latent_dim)

    # ---- 1. Encode all test data ----
    all_z, all_mu, all_logvar = [], [], []
    all_orig, all_recon = [], []
    n_test = len(test_dataset)

    with torch.no_grad():
        for idx in range(n_test):
            row = test_dataset[idx]
            x = row["waveform"].unsqueeze(0).to(dev)
            z, mu, logvar = _encode_batch(model, model_name, x)
            all_z.append(z.squeeze(0).cpu().numpy())
            if mu is not None:
                all_mu.append(mu.squeeze(0).cpu().numpy())
                all_logvar.append(logvar.squeeze(0).cpu().numpy())

            if model_name in ("swae", "convswae"):
                x_recon, _ = model(x)
            elif model_name == "tcvae":
                x_recon, _, _, _ = model(x)
            else:
                x_recon, _, _ = model(x)
            all_orig.append(x.squeeze(0).cpu().numpy() * LPOWER_SCALE)
            all_recon.append(x_recon.squeeze(0).cpu().numpy() * LPOWER_SCALE)

    z_arr = np.array(all_z)
    mu_arr = np.array(all_mu) if all_mu else None
    logvar_arr = np.array(all_logvar) if all_logvar else None
    orig_arr = np.array(all_orig)
    recon_arr = np.array(all_recon)

    # ---- 2. Reconstruction metrics ----
    logger.info("Computing reconstruction metrics...")
    metric_names = list(METRIC_FNS.keys())
    per_sample = {m: [] for m in metric_names}
    for i in range(n_test):
        for mname, mfn in METRIC_FNS.items():
            per_sample[mname].append(mfn(orig_arr[i], recon_arr[i]))

    metrics_summary = {}
    for mname in metric_names:
        arr = np.array(per_sample[mname])
        metrics_summary[mname] = {"mean": float(arr.mean()), "std": float(arr.std())}
        logger.info("  %s: mean=%.6f  std=%.6f", mname, arr.mean(), arr.std())

    # Write CSV
    csv_path = output_dir / "metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["metric", "n", "mean", "std"])
        w.writeheader()
        for mname in metric_names:
            w.writerow({"metric": mname, "n": n_test, **metrics_summary[mname]})

    # ---- 3. Active units ----
    if mu_arr is not None:
        au = _active_units(mu_arr)
        logger.info("Active units: %d / %d (threshold=1e-2)", au, cfg.model.latent_dim)
    else:
        au = _active_units(z_arr)
        logger.info("Active units (from z): %d / %d", au, cfg.model.latent_dim)

    # ---- 4. KL per dimension ----
    if mu_arr is not None and logvar_arr is not None:
        kl_per_dim = 0.5 * (mu_arr**2 + np.exp(logvar_arr) - 1 - logvar_arr).mean(axis=0)
        _plot_kl_per_dim(kl_per_dim, output_dir / "kl_per_dim.png")
        logger.info("KL per dim: %s", np.array2string(kl_per_dim, precision=4, separator=", "))
    else:
        kl_per_dim = None

    # ---- 5. t-SNE ----
    logger.info("Computing t-SNE...")
    n_prior = min(n_gen, len(z_arr))
    z_prior = np.random.randn(n_prior, cfg.model.latent_dim).astype(np.float32)
    _plot_tsne(z_arr, z_prior, output_dir / "tsne.png", title=f"t-SNE: {model_name} latent space")

    # ---- 6. Latent traversal ----
    logger.info("Generating latent traversals...")
    _plot_latent_traversal(model, model_name, cfg, time_ns, output_dir / "traversal.png")

    # ---- 7. Reconstruction comparison ----
    rng = np.random.default_rng(seed)
    show_idx = rng.choice(n_test, size=min(n_recon_show, n_test), replace=False)
    _plot_recon_comparison(
        time_ns,
        [orig_arr[i] for i in show_idx],
        [recon_arr[i] for i in show_idx],
        output_dir / "recon_comparison.png",
    )

    # ---- 8. Distribution comparison (MMD) ----
    logger.info("Generating %d samples for distribution comparison...", n_gen)
    gen_waveforms = []
    with torch.no_grad():
        for i in range(n_gen):
            z = torch.randn(1, cfg.model.latent_dim, device=dev)
            x_gen = model.decode(z).squeeze(0).cpu().numpy() * LPOWER_SCALE
            gen_waveforms.append(x_gen)
    gen_arr = np.array(gen_waveforms)

    # Use a subset of real data for MMD
    real_subset_idx = rng.choice(total, size=min(n_gen, total), replace=False)
    real_for_mmd = []
    for idx in real_subset_idx:
        row = dataset[int(idx)]
        real_for_mmd.append(row["waveform"].numpy() * LPOWER_SCALE)
    real_arr_full = np.array(real_for_mmd)

    mmd_val = _mmd_rbf(real_arr_full, gen_arr)
    logger.info("MMD (RBF kernel): %.8f", mmd_val)

    _plot_distribution_comparison(time_ns, real_arr_full, gen_arr, output_dir / "distribution_comparison.png")

    # ---- 9. Summary ----
    summary = {
        "model": model_name,
        "latent_dim": cfg.model.latent_dim,
        "active_units": au,
        "mmd_rbf": mmd_val,
        "metrics": metrics_summary,
        "kl_per_dim": kl_per_dim.tolist() if kl_per_dim is not None else None,
    }

    # Save summary as npz
    np.savez(
        output_dir / "analysis.npz",
        z=z_arr,
        mu=mu_arr,
        logvar=logvar_arr,
        kl_per_dim=kl_per_dim if kl_per_dim is not None else np.array([]),
        orig=orig_arr,
        recon=recon_arr,
        gen=gen_arr,
        allow_pickle=True,
    )

    # Save text summary
    with open(output_dir / "summary.txt", "w") as f:
        f.write(f"Model: {model_name}\n")
        f.write(f"Latent dim: {cfg.model.latent_dim}\n")
        f.write(f"Active units: {au} / {cfg.model.latent_dim}\n")
        f.write(f"MMD (RBF): {mmd_val:.8f}\n\n")
        f.write("Reconstruction metrics:\n")
        for mname in metric_names:
            m = metrics_summary[mname]
            f.write(f"  {mname}: mean={m['mean']:.6f} std={m['std']:.6f}\n")
        if kl_per_dim is not None:
            f.write(f"\nKL per dim: {kl_per_dim.tolist()}\n")

    logger.info("Analysis complete. Results saved to %s", output_dir)
    return summary


def main() -> None:
    ps = argparse.ArgumentParser(description="VAE comprehensive analysis")
    ps.add_argument("--checkpoint", type=str, required=True)
    ps.add_argument("--database", type=str, default=None)
    ps.add_argument("--out_dir", type=str, default=None)
    ps.add_argument("--n_gen", type=int, default=1000, help="Number of generated samples for distribution comparison")
    ps.add_argument("--n_recon_show", type=int, default=8, help="Number of recon pairs to visualize")
    ps.add_argument("--device", type=str, default=None)
    ps.add_argument("--seed", type=int, default=42)
    args = ps.parse_args()
    analyze(args.checkpoint, args.database, args.out_dir, args.n_gen, args.n_recon_show, args.device, args.seed)


if __name__ == "__main__":
    main()
