"""Sweep VAE/ConvVAE/SWAE hyperparameters and evaluate each run.

Usage:
    python scripts/vae_sweep.py [--phase 1|2|3]

Phases:
  1. Latent dim sweep for all 3 architectures
  2. Beta sweep (best latent_dim from phase 1)
  3. Capacity sweep (best latent+beta from phase 2)
"""

import json
import logging
import subprocess
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent

SWEEP_CONFIGS = {
    "phase1_latent": [
        # VAE latent sweep
        {"name": "vae_ld5", "config": "vae", "model.latent_dim": 5, "optim.beta": 0.01, "optim.beta_start": 0.0, "optim.beta_end": 0.01},
        {"name": "vae_ld10", "config": "vae", "model.latent_dim": 10, "optim.beta": 0.01, "optim.beta_start": 0.0, "optim.beta_end": 0.01},
        {"name": "vae_ld16", "config": "vae", "model.latent_dim": 16, "optim.beta": 0.01, "optim.beta_start": 0.0, "optim.beta_end": 0.01},
        {"name": "vae_ld32", "config": "vae", "model.latent_dim": 32, "optim.beta": 0.01, "optim.beta_start": 0.0, "optim.beta_end": 0.01},
        # ConvVAE latent sweep
        {"name": "convvae_ld5", "config": "convvae", "model.latent_dim": 5, "optim.beta": 0.01, "optim.beta_start": 0.0, "optim.beta_end": 0.01},
        {"name": "convvae_ld10", "config": "convvae", "model.latent_dim": 10, "optim.beta": 0.01, "optim.beta_start": 0.0, "optim.beta_end": 0.01},
        {"name": "convvae_ld16", "config": "convvae", "model.latent_dim": 16, "optim.beta": 0.01, "optim.beta_start": 0.0, "optim.beta_end": 0.01},
        {"name": "convvae_ld32", "config": "convvae", "model.latent_dim": 32, "optim.beta": 0.01, "optim.beta_start": 0.0, "optim.beta_end": 0.01},
        # SWAE latent sweep
        {"name": "swae_ld5", "config": "swae", "model.latent_dim": 5, "optim.beta": 0.05, "optim.beta_start": 0.0, "optim.beta_end": 0.05},
        {"name": "swae_ld10", "config": "swae", "model.latent_dim": 10, "optim.beta": 0.05, "optim.beta_start": 0.0, "optim.beta_end": 0.05},
        {"name": "swae_ld16", "config": "swae", "model.latent_dim": 16, "optim.beta": 0.05, "optim.beta_start": 0.0, "optim.beta_end": 0.05},
        {"name": "swae_ld32", "config": "swae", "model.latent_dim": 32, "optim.beta": 0.05, "optim.beta_start": 0.0, "optim.beta_end": 0.05},
    ],
    "phase2_beta": [
        # VAE beta sweep (best ld from phase1)
        {"name": "vae_b001", "config": "vae", "optim.beta": 0.001, "optim.beta_start": 0.0, "optim.beta_end": 0.001},
        {"name": "vae_b005", "config": "vae", "optim.beta": 0.005, "optim.beta_start": 0.0, "optim.beta_end": 0.005},
        {"name": "vae_b01", "config": "vae", "optim.beta": 0.01, "optim.beta_start": 0.0, "optim.beta_end": 0.01},
        {"name": "vae_b05", "config": "vae", "optim.beta": 0.05, "optim.beta_start": 0.0, "optim.beta_end": 0.05},
        # ConvVAE beta sweep
        {"name": "convvae_b001", "config": "convvae", "optim.beta": 0.001, "optim.beta_start": 0.0, "optim.beta_end": 0.001},
        {"name": "convvae_b005", "config": "convvae", "optim.beta": 0.005, "optim.beta_start": 0.0, "optim.beta_end": 0.005},
        {"name": "convvae_b01", "config": "convvae", "optim.beta": 0.01, "optim.beta_start": 0.0, "optim.beta_end": 0.01},
        {"name": "convvae_b05", "config": "convvae", "optim.beta": 0.05, "optim.beta_start": 0.0, "optim.beta_end": 0.05},
        # SWAE beta sweep
        {"name": "swae_b001", "config": "swae", "optim.beta": 0.001, "optim.beta_start": 0.0, "optim.beta_end": 0.001},
        {"name": "swae_b005", "config": "swae", "optim.beta": 0.005, "optim.beta_start": 0.0, "optim.beta_end": 0.005},
        {"name": "swae_b01", "config": "swae", "optim.beta": 0.01, "optim.beta_start": 0.0, "optim.beta_end": 0.01},
        {"name": "swae_b05", "config": "swae", "optim.beta": 0.05, "optim.beta_start": 0.0, "optim.beta_end": 0.05},
        {"name": "swae_b1", "config": "swae", "optim.beta": 0.1, "optim.beta_start": 0.0, "optim.beta_end": 0.1},
    ],
    "phase3_capacity": [
        # VAE wider
        {"name": "vae_wide", "config": "vae", "model.hidden_dims": "[512,256]"},
        {"name": "vae_deep", "config": "vae", "model.hidden_dims": "[512,256,128]"},
        # ConvVAE deeper channels
        {"name": "convvae_deep", "config": "convvae", "model.enc_channels": "[32,64,128,256,512]"},
        # SWAE wider/deeper
        {"name": "swae_wide", "config": "swae", "model.hidden_dims": "[512,256]"},
        {"name": "swae_deep", "config": "swae", "model.hidden_dims": "[512,256,128]"},
        # SWAE with non_negative decoder (laser power >= 0)
        {"name": "swae_pos", "config": "swae", "model.non_negative_decoder": True},
    ],
}


def find_latest_ckpt(model_name: str) -> Path | None:
    """Find the most recently modified best_model.pth for a given model."""
    ckpt_dirs = sorted((ROOT / "ckpts" / model_name).glob("2026-04-*/*"))
    if not ckpt_dirs:
        return None
    latest = ckpt_dirs[-1]
    ckpt = latest / "best_model.pth"
    return ckpt if ckpt.exists() else None


def run_one(cfg: dict) -> dict | None:
    name = cfg.pop("name")
    config_name = cfg.pop("config")

    overrides = [f"{k}={v}" for k, v in cfg.items()]
    overrides.extend([
        "logging.wandb.mode=offline",
        "optim.patience=30",
        "optim.epochs=500",
    ])

    train_cmd = [sys.executable, "-m", "src.co4icf.vae.train", f"--config-name={config_name}"] + overrides
    logger.info("Training: %s", " ".join(train_cmd))

    try:
        proc = subprocess.run(train_cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=600)
        if proc.returncode != 0:
            logger.error("Training failed for %s:\n%s", name, proc.stderr[-500:] if proc.stderr else "")
            return None
    except subprocess.TimeoutExpired:
        logger.error("Training timed out for %s", name)
        return None

    ckpt_path = find_latest_ckpt(config_name)
    if ckpt_path is None:
        logger.error("No checkpoint found for %s", name)
        return None

    analyze_cmd = [
        sys.executable, "-m", "src.co4icf.vae.analyze",
        "--checkpoint", str(ckpt_path),
        "--n_gen", "500",
        "--device", "cpu",
        "--out_dir", str(ckpt_path.parent / "analysis"),
    ]
    try:
        proc = subprocess.run(analyze_cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=300)
        if proc.returncode != 0:
            logger.error("Analysis failed for %s:\n%s", name, proc.stderr[-500:] if proc.stderr else "")
            return None
    except subprocess.TimeoutExpired:
        logger.error("Analysis timed out for %s", name)
        return None

    # Parse summary
    result = {"name": name, "config": config_name, **cfg}
    summary_path = ckpt_path.parent / "analysis" / "summary.txt"
    if summary_path.exists():
        for line in summary_path.read_text().splitlines():
            if "Active units:" in line:
                result["active_units"] = line.split(":")[1].strip()
            elif "MMD" in line:
                result["mmd"] = line.split(":")[1].strip()
            elif "mse:" in line:
                result["mse"] = line.split("mean=")[1].split()[0] if "mean=" in line else ""
            elif "r2:" in line:
                result["r2"] = line.split("mean=")[1].split()[0] if "mean=" in line else ""
            elif "pearson:" in line:
                result["pearson"] = line.split("mean=")[1].split()[0] if "mean=" in line else ""
    return result


def run_sweep(phase: str | None = None):
    results_path = ROOT / "sweep_results.json"
    existing = json.loads(results_path.read_text()) if results_path.exists() else []
    completed_names = {r["name"] for r in existing}

    phases_to_run = [phase] if phase else ["phase1_latent", "phase2_beta", "phase3_capacity"]
    all_configs = []
    for p in phases_to_run:
        all_configs.extend(SWEEP_CONFIGS.get(p, []))

    for cfg in all_configs:
        name = cfg["name"]
        if name in completed_names:
            logger.info("Skipping %s (already completed)", name)
            continue

        logger.info("\n" + "=" * 60)
        logger.info("Running: %s", name)
        logger.info("=" * 60)

        result = run_one(cfg.copy())
        if result:
            existing.append(result)
            results_path.write_text(json.dumps(existing, indent=2))
            logger.info("Saved: %s", name)

    # Print comparison table
    logger.info("\n" + "=" * 80)
    logger.info("FULL SWEEP RESULTS")
    logger.info("=" * 80)
    header = f"{'Name':<20} {'MSE':>8} {'R2':>8} {'Pearson':>8} {'AU':>8} {'MMD':>10}"
    logger.info(header)
    logger.info("-" * 80)
    for r in existing:
        logger.info(
            "%-20s %8s %8s %8s %8s %10s",
            r.get("name", "?"),
            r.get("mse", "?"),
            r.get("r2", "?"),
            r.get("pearson", "?"),
            r.get("active_units", "?"),
            r.get("mmd", "?"),
        )


if __name__ == "__main__":
    import argparse
    ps = argparse.ArgumentParser()
    ps.add_argument("--phase", type=str, default=None, choices=["1", "2", "3"])
    args = ps.parse_args()
    phase_map = {"1": "phase1_latent", "2": "phase2_beta", "3": "phase3_capacity"}
    run_sweep(phase_map.get(args.phase))
