"""Standalone infer: visualize reconstructions and prior samples."""

import argparse
import logging
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf

from src.co4icf.vae.dataset.h5dataset import DEFAULT_TIME_START, DEFAULT_TIME_STEP, DEFAULT_TIME_STOP, VAEDataset
from src.co4icf.vae.utils import build_model, load_checkpoint_weights, seed_everything

matplotlib.use("Agg")
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _plot_compare(
    time_ns: np.ndarray,
    waveforms: list[tuple[str, np.ndarray]],
    title: str,
    out_path: str,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 3))
    for label, y in waveforms:
        ax.plot(time_ns, y, label=label, linewidth=1.4)
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("LPOWER (normalized)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    ps = argparse.ArgumentParser(description="VAE infer: visualize reconstructions & prior samples")
    ps.add_argument("--checkpoint", type=str, required=True)
    ps.add_argument("--database", type=str, default=None)
    ps.add_argument("--out_dir", type=str, default=None)
    ps.add_argument("--n_recon", type=int, default=5, help="Number of reconstructions to plot")
    ps.add_argument("--n_sample", type=int, default=5, help="Number of prior samples to plot")
    ps.add_argument("--device", type=str, default=None)
    ps.add_argument("--seed", type=int, default=42)
    args = ps.parse_args()

    seed_everything(args.seed)
    ckpt_path = Path(args.checkpoint)
    cfg_path = ckpt_path.parent / ".hydra" / "config.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config not found at {cfg_path}")
    cfg = OmegaConf.load(str(cfg_path))

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = cfg.model.name.lower()

    model = build_model(cfg.model)
    load_checkpoint_weights(model, str(ckpt_path), device)
    model.to(device).eval()

    t0 = float(cfg.data.get("time_start", DEFAULT_TIME_START))
    t1 = float(cfg.data.get("time_stop", DEFAULT_TIME_STOP))
    dt = float(cfg.data.get("time_step", DEFAULT_TIME_STEP))
    time_ns = np.arange(t0, t1, dt, dtype=np.float64)

    out_dir = Path(args.out_dir) if args.out_dir else ckpt_path.parent / "infer"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- Reconstructions ----
    database = args.database or cfg.data.get("database_path")
    if database and args.n_recon > 0:
        dataset = VAEDataset(h5_path=str(database))
        rng = np.random.default_rng(args.seed)
        indices = rng.choice(len(dataset), size=min(args.n_recon, len(dataset)), replace=False)

        logger.info("Plotting %d reconstructions", len(indices))
        with torch.no_grad():
            for i, idx in enumerate(indices):
                x = dataset[int(idx)]["waveform"].unsqueeze(0).to(device)
                if model_name in ("swae", "convswae"):
                    x_recon, _ = model(x)
                elif model_name == "tcvae":
                    x_recon, _, _, _ = model(x)
                else:
                    x_recon, _, _ = model(x)

                _plot_compare(
                    time_ns,
                    [("Original", x.squeeze(0).cpu().numpy()),
                     ("Reconstructed", x_recon.squeeze(0).cpu().numpy())],
                    title=f"Reconstruction #{i}",
                    out_path=str(out_dir / f"recon_{i:04d}.png"),
                )

    # ---- Prior samples ----
    if args.n_sample > 0:
        logger.info("Plotting %d prior samples", args.n_sample)
        with torch.no_grad():
            for i in range(args.n_sample):
                z = torch.randn(1, cfg.model.latent_dim, device=device)
                x_gen = model.decode(z)
                _plot_compare(
                    time_ns,
                    [("Generated", x_gen.squeeze(0).cpu().numpy())],
                    title=f"Sample #{i}",
                    out_path=str(out_dir / f"sample_{i:04d}.png"),
                )

    logger.info("Saved to %s", out_dir)


if __name__ == "__main__":
    main()
