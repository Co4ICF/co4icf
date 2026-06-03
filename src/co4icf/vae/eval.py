"""Standalone eval: compute reconstruction metrics on test set and write CSV."""

import argparse
import csv
import logging
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from src.co4icf.vae.dataset.h5dataset import VAEDataset
from src.co4icf.vae.utils import build_model, load_checkpoint_weights, seed_everything

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ---- metric helpers (per-sample, 1-D vectors) ----


def _mse(y: torch.Tensor, yhat: torch.Tensor) -> float:
    return float(torch.mean((y - yhat) ** 2).item())


def _mae(y: torch.Tensor, yhat: torch.Tensor) -> float:
    return float(torch.mean(torch.abs(y - yhat)).item())


def _r2(y: torch.Tensor, yhat: torch.Tensor) -> float:
    ss_res = torch.sum((y - yhat) ** 2)
    ss_tot = torch.sum((y - torch.mean(y)) ** 2)
    return float((1 - ss_res / (ss_tot + 1e-12)).item())


def _pearson(y: torch.Tensor, yhat: torch.Tensor) -> float:
    y_c = y - y.mean()
    yh_c = yhat - yhat.mean()
    num = torch.sum(y_c * yh_c)
    den = torch.sqrt(torch.sum(y_c**2) * torch.sum(yh_c**2) + 1e-12)
    return float((num / den).item())


def _cosine(y: torch.Tensor, yhat: torch.Tensor) -> float:
    return float(torch.nn.functional.cosine_similarity(y.unsqueeze(0), yhat.unsqueeze(0)).item())


METRIC_FNS = {
    "mse": _mse,
    "mae": _mae,
    "r2": _r2,
    "pearson": _pearson,
    "cosine": _cosine,
}


def main() -> None:
    ps = argparse.ArgumentParser(description="VAE eval: reconstruction metrics → CSV")
    ps.add_argument("--checkpoint", type=str, required=True, help="Path to best_model.pth")
    ps.add_argument("--database", type=str, default=None, help="H5 database path (default: from config)")
    ps.add_argument("--out_dir", type=str, default=None)
    ps.add_argument("--num_tests", type=int, default=None, help="Max samples to evaluate (default: all)")
    ps.add_argument("--device", type=str, default=None)
    ps.add_argument("--seed", type=int, default=42)
    args = ps.parse_args()

    seed_everything(args.seed)

    # Load config from .hydra next to checkpoint
    ckpt_path = Path(args.checkpoint)
    cfg_path = ckpt_path.parent / ".hydra" / "config.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config not found at {cfg_path}")
    cfg = OmegaConf.load(str(cfg_path))

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build model and load weights
    model = build_model(cfg.model)
    load_checkpoint_weights(model, str(ckpt_path), device)
    model.to(device).eval()

    # Build test dataset (same split as training)
    database = args.database or cfg.data.get("database_path")
    if database is None:
        raise ValueError("database path not provided")
    dataset = VAEDataset(h5_path=str(database), include_target=cfg.data.get("include_target", False))

    total = len(dataset)
    train_size = int(cfg.dataloader.train_split * total)
    val_size = int(cfg.dataloader.val_split * total)
    _, _, test_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size, total - train_size - val_size]
    )

    n_test = len(test_dataset)
    if args.num_tests is not None:
        n_test = min(n_test, args.num_tests)
    indices = list(range(n_test))

    logger.info("Evaluating %d test samples on %s", n_test, device)

    metric_names = list(METRIC_FNS.keys())
    per_sample: dict[str, list[float]] = {m: [] for m in metric_names}

    with torch.no_grad():
        for idx in indices:
            row = test_dataset[idx]
            x = row["waveform"].unsqueeze(0).to(device)

            if cfg.model.name.lower() in ("swae", "convswae"):
                x_recon, _ = model(x)
            elif cfg.model.name.lower() == "tcvae":
                x_recon, _, _, _ = model(x)
            else:
                x_recon, _, _ = model(x)

            x = x.squeeze(0)
            x_recon = x_recon.squeeze(0)

            for mname, mfn in METRIC_FNS.items():
                per_sample[mname].append(mfn(x, x_recon))

    # Aggregate
    out_dir = Path(args.out_dir) if args.out_dir else ckpt_path.parent / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    fieldnames = ["metric", "n", "mean", "std"]
    rows: list[dict] = []
    for mname in metric_names:
        arr = np.asarray(per_sample[mname], dtype=np.float64)
        rows.append({
            "metric": mname,
            "n": len(arr),
            "mean": float(np.mean(arr)) if arr.size > 0 else "",
            "std": float(np.std(arr)) if arr.size > 0 else "",
        })
        logger.info("%s: mean=%.6f  std=%.6f", mname, rows[-1]["mean"], rows[-1]["std"])

    csv_path = out_dir / "metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    logger.info("Wrote metrics CSV: %s", csv_path)


if __name__ == "__main__":
    main()
