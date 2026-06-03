"""Phase 1 sweep: latent_dim × beta_tc for β-TCVAE with corrected KL scaling.

Previous sweep failed because alpha/gamma/beta_tc were ~1000x too large
(KL terms ~100-200, recon ~0.01). Now using alpha=0.001, gamma=0.001 as baseline
and sweeping beta_tc for disentanglement control.

Runs 8 configurations sequentially on local GPU.
"""

import logging
import subprocess
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s")
logger = logging.getLogger(__name__)

CONFIG_ROOT = Path(__file__).resolve().parent.parent / "src" / "co4icf" / "vae" / "configs"

SWEEP = [
    # Phase 1a: Quick screening (500 epochs, 2 cycles) — ~8 min each
    {"latent_dim": 6,  "beta_tc": 0.001, "alpha": 0.001, "gamma": 0.001, "epochs": 500, "cycles": 2},
    {"latent_dim": 6,  "beta_tc": 0.002, "alpha": 0.001, "gamma": 0.001, "epochs": 500, "cycles": 2},
    {"latent_dim": 6,  "beta_tc": 0.005, "alpha": 0.001, "gamma": 0.001, "epochs": 500, "cycles": 2},
    {"latent_dim": 8,  "beta_tc": 0.001, "alpha": 0.001, "gamma": 0.001, "epochs": 500, "cycles": 2},
    {"latent_dim": 8,  "beta_tc": 0.002, "alpha": 0.001, "gamma": 0.001, "epochs": 500, "cycles": 2},
    {"latent_dim": 8,  "beta_tc": 0.005, "alpha": 0.001, "gamma": 0.001, "epochs": 500, "cycles": 2},
    {"latent_dim": 12, "beta_tc": 0.001, "alpha": 0.001, "gamma": 0.001, "epochs": 500, "cycles": 2},
    {"latent_dim": 12, "beta_tc": 0.002, "alpha": 0.001, "gamma": 0.001, "epochs": 500, "cycles": 2},
]


def run_one(idx: int, params: dict) -> None:
    overrides = [
        f"model.latent_dim={params['latent_dim']}",
        f"optim.beta_tc={params['beta_tc']}",
        f"optim.alpha={params['alpha']}",
        f"optim.gamma={params['gamma']}",
        f"optim.epochs={params['epochs']}",
        f"optim.cyclical_beta_cycles={params['cycles']}",
        f"logging.wandb.wandb_run_name=tcvae_v2_sweep_ld{params['latent_dim']}_btc{params['beta_tc']}",
    ]
    cmd = [
        sys.executable, "-m", "src.co4icf.vae.train",
        "--config-name", "tcvae",
        "--config-path", str(CONFIG_ROOT),
    ] + overrides

    logger.info("=== Run %d/%d: ld=%d beta_tc=%.4f ===", idx + 1, len(SWEEP), params["latent_dim"], params["beta_tc"])
    subprocess.run(cmd, check=True)
    logger.info("=== Run %d/%d complete ===", idx + 1, len(SWEEP))


def main() -> None:
    logger.info("Starting Phase 1 v2 sweep (corrected KL scaling): %d runs", len(SWEEP))
    for i, params in enumerate(SWEEP):
        run_one(i, params)
    logger.info("All sweep runs complete.")


if __name__ == "__main__":
    main()
