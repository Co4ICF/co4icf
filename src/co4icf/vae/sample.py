"""Sample waveforms from a trained VAE decoder and write an H5 file following schema v2."""

import argparse
import logging
from pathlib import Path

import h5py
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from src.co4icf.pipeline.schema import GLOBAL_SCALE, QUANTITY_DEFS, SCHEMA_VERSION
DEFAULT_TIME_START = -6.0
DEFAULT_TIME_STOP = 2.0
DEFAULT_TIME_STEP = 0.05
from src.co4icf.vae.utils import build_model, load_checkpoint_weights, seed_everything

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _build_time_seq(cfg: DictConfig) -> np.ndarray:
    t0 = float(cfg.data.get("time_start", DEFAULT_TIME_START))
    t1 = float(cfg.data.get("time_stop", DEFAULT_TIME_STOP))
    dt = float(cfg.data.get("time_step", DEFAULT_TIME_STEP))
    return np.arange(t0, t1, dt, dtype=np.float32)


def sample_to_h5(
    model: torch.nn.Module,
    cfg: DictConfig,
    n_samples: int,
    output_path: str | Path,
    device: torch.device | None = None,
) -> Path:
    """Sample waveforms from prior and write an H5 file following schema v2.

    Reusable by both CLI and trainer.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if device is None:
        device = next(model.parameters()).device

    latent_dim = cfg.model.latent_dim
    time_seq = _build_time_seq(cfg)
    lpower_scale = float(GLOBAL_SCALE.get("LPOWER", 1.0) or 1.0)
    lpower_def = QUANTITY_DEFS.get("LPOWER")
    time_def = QUANTITY_DEFS.get("TIME")

    model.eval()
    with h5py.File(output_path, "w") as f:
        # ── Schema group ──
        schema_grp = f.create_group("schema")
        schema_grp.attrs["version"] = SCHEMA_VERSION
        schema_grp.attrs["source"] = f"vae_sample"

        for qname in ("TIME", "LPOWER"):
            qdef = QUANTITY_DEFS.get(qname)
            if qdef is not None:
                q_grp = schema_grp.create_group(qname)
                q_grp.attrs["type"] = qdef.shape_rule.value
                q_grp.attrs["unit"] = qdef.unit
                q_grp.attrs["description"] = qdef.description
                if qdef.native_unit:
                    q_grp.attrs["native_unit"] = qdef.native_unit
                    q_grp.attrs["conversion_factor"] = qdef.conversion_factor

        f.attrs["schema_version"] = SCHEMA_VERSION
        shots_grp = f.create_group("shots")

        with torch.no_grad():
            for i in range(n_samples):
                z = torch.randn(1, latent_dim, device=device)
                x_gen = model.decode(z).squeeze(0).cpu().numpy().astype(np.float32)
                lpower = (x_gen * lpower_scale).astype(np.float32)

                shot_key = f"sample_{i:06d}"
                shot = shots_grp.create_group(shot_key)
                shot.attrs["source"] = "vae_prior_sample"

                # TIME (ns)
                ds_t = shot.create_dataset("TIME", data=time_seq, compression="gzip", compression_opts=6)
                if time_def is not None:
                    ds_t.attrs["unit"] = time_def.unit
                    ds_t.attrs["description"] = time_def.description
                    if time_def.native_unit:
                        ds_t.attrs["native_unit"] = time_def.native_unit
                        ds_t.attrs["conversion_factor"] = time_def.conversion_factor

                # LPOWER (TW)
                ds_l = shot.create_dataset("LPOWER", data=lpower, compression="gzip", compression_opts=6)
                if lpower_def is not None:
                    ds_l.attrs["unit"] = lpower_def.unit
                    ds_l.attrs["description"] = lpower_def.description
                    if lpower_def.native_unit:
                        ds_l.attrs["native_unit"] = lpower_def.native_unit
                        ds_l.attrs["conversion_factor"] = lpower_def.conversion_factor

    logger.info("Wrote %d samples → %s", n_samples, output_path)
    return output_path


def main() -> None:
    ps = argparse.ArgumentParser(description="Sample waveforms from trained VAE → H5 (schema v2)")
    ps.add_argument("--checkpoint", type=str, required=True, help="Path to best_model.pth")
    ps.add_argument("--output", type=str, required=True, help="Output H5 file path")
    ps.add_argument("--n_samples", type=int, default=1000, help="Number of waveforms to generate")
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

    model = build_model(cfg.model)
    load_checkpoint_weights(model, str(ckpt_path), device)
    model.to(device)

    sample_to_h5(model, cfg, args.n_samples, args.output, device)


if __name__ == "__main__":
    main()
