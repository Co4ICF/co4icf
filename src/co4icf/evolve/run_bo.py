"""Bayesian Optimization for laser waveform optimization.

Uses BoTorch to optimize latent vector z that maximizes peak_density
via decoder + surrogate pipeline.

Usage:
    icf-run-bo --config src/co4icf/evolve/configs/bo.yaml
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
import yaml
from botorch.acquisition import qExpectedImprovement, qUpperConfidenceBound
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.optim import optimize_acqf
from botorch.utils.transforms import normalize, unnormalize
from gpytorch.mlls import ExactMarginalLogLikelihood
from omegaconf import OmegaConf
from torch.quasirandom import SobolEngine

from src.co4icf.pipeline.schema import GLOBAL_SCALE

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(name)s %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


class WaveformObjective:
    """BO objective: z -> reward via decoder + surrogate."""

    def __init__(self, config: dict):
        env_cfg = config["env"]
        self.device = torch.device(env_cfg.get("device", "cpu"))
        self.latent_dim = env_cfg["latent_dim"]
        self.energy_threshold = float(env_cfg["energy_threshold"])
        self.energy_penalty = float(env_cfg["energy_penalty"])
        self.r1 = float(env_cfg.get("r1", 0.05204))
        self.r2 = float(env_cfg.get("r2", 0.007009))
        self.r3 = float(env_cfg.get("r3", 0.001796))

        # Load decoder from co4icf.vae
        self._load_decoder(env_cfg)
        # Load surrogate from co4icf.surrogate
        self._load_surrogate(env_cfg)

        self.n_evals = 0

    def _load_decoder(self, env_cfg: dict):
        from src.co4icf.vae.utils import build_model, load_checkpoint_weights

        ckpt_path = env_cfg["decoder_ckpt"]
        config_path = env_cfg.get("decoder_config")
        if config_path is None:
            config_path = str(Path(ckpt_path).parent / ".hydra" / "config.yaml")
        cfg = OmegaConf.load(config_path)

        self.decoder = build_model(cfg.model)
        load_checkpoint_weights(self.decoder, ckpt_path, self.device)
        self.decoder.eval()

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.wf_mean = self._to_tensor(ckpt.get("wf_mean"))
        self.wf_std = self._to_tensor(ckpt.get("wf_std"))
        self.wf_max = self._to_tensor(ckpt.get("waveform_max"))
        self.waveform_dim = cfg.model.input_dim

    def _load_surrogate(self, env_cfg: dict):
        from src.co4icf.surrogate.train_utils import build_model

        ckpt_path = env_cfg["surrogate_ckpt"]
        config_path = env_cfg["surrogate_config"]
        cfg = OmegaConf.load(config_path)

        self.surrogate = build_model(cfg.model)
        checkpoint = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            if "ema_state_dict" in checkpoint:
                self.surrogate.load_state_dict(checkpoint["ema_state_dict"])
            else:
                self.surrogate.load_state_dict(checkpoint["model_state_dict"])
        else:
            self.surrogate.load_state_dict(checkpoint)
        self.surrogate.to(self.device).eval()

        self.target_quantities = tuple(
            cfg.data.get("target_quantities", [
                "new_ablation_mass_avg_density",
                "new_ablation_mass_avg_velocity",
                "new_ablation_mass_avg_temperature",
                "ablation_boundary",
                "new_ablation_boundary_radius",
            ])
        )

    def _to_tensor(self, x):
        if x is None:
            return None
        if isinstance(x, torch.Tensor):
            return x.float().to(self.device)
        return torch.tensor(x, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def _decode(self, z: torch.Tensor) -> torch.Tensor:
        """z: (batch, latent_dim) -> waveform: (batch, waveform_dim) in TW."""
        out = self.decoder.decode(z)
        if isinstance(out, tuple):
            wf = out[0]
        else:
            wf = out

        if wf.shape[-1] != self.waveform_dim:
            wf = torch.nn.functional.interpolate(
                wf.unsqueeze(1), size=self.waveform_dim, mode="linear", align_corners=False,
            ).squeeze(1)

        if self.wf_mean is not None and self.wf_std is not None:
            wf = wf * self.wf_std + self.wf_mean

        if self.wf_max is not None:
            wf = wf.clamp(max=self.wf_max)
        wf = wf.clamp(min=0.0)
        return wf

    @torch.no_grad()
    def _predict_physics(self, waveform: torch.Tensor) -> torch.Tensor:
        """waveform (batch, dim) in TW -> density in g/cc."""
        scale = GLOBAL_SCALE
        s_laser = float(scale.get("LPOWER", 1.0) or 1.0)
        s_target = float(scale.get("TARGET", 1.0) or 1.0)

        batch = waveform.shape[0]
        target = torch.tensor(
            [self.r1, self.r2, self.r3], dtype=torch.float32, device=self.device,
        )
        target = (target / s_target).unsqueeze(0).expand(batch, -1)

        # waveform in TW, need erg/s for surrogate scale
        laser = waveform * 1e19 / s_laser
        x = torch.cat([laser, target], dim=1)

        y_pred = self.surrogate(x).reshape(batch, -1)

        density_key = "new_ablation_mass_avg_density"
        if density_key in self.target_quantities:
            idx = list(self.target_quantities).index(density_key)
            offset = idx * self.waveform_dim
            s_q = float(scale.get(density_key, 1.0) or 1.0)
            return y_pred[:, offset:offset + self.waveform_dim] * s_q

        s_q = float(scale.get(self.target_quantities[0], 1.0) or 1.0)
        return y_pred[:, :self.waveform_dim] * s_q

    def __call__(self, z: torch.Tensor) -> torch.Tensor:
        if z.ndim == 1:
            z = z.unsqueeze(0)
        z = z.to(self.device)

        waveform_tw = self._decode(z)
        waveform_phys = waveform_tw * 1e19  # TW -> erg/s

        density = self._predict_physics(waveform_tw)
        peak_density = density.max(dim=1).values

        reward = peak_density * 1e-3
        energy = waveform_phys.sum(dim=1)
        violation = (energy - self.energy_threshold).clamp(min=0.0)
        reward = reward - self.energy_penalty * violation

        self.n_evals += z.shape[0]
        return reward.unsqueeze(-1)


def run_bo(config: dict) -> dict:
    bo_cfg = config["bo"]
    seed = bo_cfg.get("seed", 42)
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device(config["env"].get("device", "cpu"))
    latent_dim = config["env"]["latent_dim"]
    z_lower = float(bo_cfg.get("z_lower", -3.0))
    z_upper = float(bo_cfg.get("z_upper", 3.0))
    n_init = int(bo_cfg.get("n_init", 50))
    n_iter = int(bo_cfg.get("n_iter", 500))
    batch_size = int(bo_cfg.get("batch_size", 4))
    acq_name = bo_cfg.get("acq_function", "qEI").upper()
    ucb_beta = float(bo_cfg.get("ucb_beta", 0.2))
    log_interval = int(bo_cfg.get("log_interval", 10))
    save_dir = bo_cfg.get("save_dir", "./bo_results")
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    bounds = torch.tensor(
        [[z_lower] * latent_dim, [z_upper] * latent_dim],
        dtype=torch.float64, device=device,
    )

    logger.info("BO: latent_dim=%d, n_init=%d, n_iter=%d, batch=%d, acq=%s",
                latent_dim, n_init, n_iter, batch_size, acq_name)

    objective = WaveformObjective(config)

    # Sobol initialization
    sobol = SobolEngine(dimension=latent_dim, scramble=True, seed=seed)
    raw_samples = sobol.draw(n_init).to(dtype=torch.float64, device=device)
    train_X = unnormalize(raw_samples, bounds)
    train_Y = objective(train_X.float()).to(dtype=torch.float64)

    logger.info("Initial best reward = %.6f", train_Y.max().item())

    # BO loop
    history = {"iter": [], "best_reward": [], "new_reward_mean": [], "n_evals": []}
    for i in range(1, n_iter + 1):
        train_X_norm = normalize(train_X, bounds)
        train_Y_norm = (train_Y - train_Y.mean()) / (train_Y.std() + 1e-8)

        gp = SingleTaskGP(train_X_norm, train_Y_norm).to(device)
        mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
        fit_gpytorch_mll(mll)

        unit_bounds = torch.zeros(2, latent_dim, dtype=torch.float64, device=device)
        unit_bounds[1] = 1.0

        if acq_name in ("QUCB", "UCB"):
            acq = qUpperConfidenceBound(model=gp, beta=ucb_beta)
        else:
            acq = qExpectedImprovement(model=gp, best_f=train_Y_norm.max())

        candidates_norm, _ = optimize_acqf(
            acq_function=acq, bounds=unit_bounds, q=batch_size,
            num_restarts=10, raw_samples=256,
        )
        candidates = unnormalize(candidates_norm, bounds)
        new_Y = objective(candidates.float()).to(dtype=torch.float64)

        train_X = torch.cat([train_X, candidates], dim=0)
        train_Y = torch.cat([train_Y, new_Y], dim=0)

        history["iter"].append(i)
        history["best_reward"].append(train_Y.max().item())
        history["new_reward_mean"].append(new_Y.mean().item())
        history["n_evals"].append(objective.n_evals)

        if i % log_interval == 0 or i == 1:
            logger.info("iter %d/%d | best=%.6f | batch_mean=%.6f",
                        i, n_iter, train_Y.max().item(), new_Y.mean().item())

    # Save results
    best_idx = train_Y.argmax()
    result = {
        "best_z": train_X[best_idx].cpu().numpy().tolist(),
        "best_reward": train_Y[best_idx].item(),
        "total_evals": objective.n_evals,
        "history": history,
    }
    np.save(Path(save_dir) / "best_z.npy", train_X[best_idx].cpu().numpy())
    np.save(Path(save_dir) / "all_X.npy", train_X.cpu().numpy())
    np.save(Path(save_dir) / "all_Y.npy", train_Y.cpu().numpy())
    with open(Path(save_dir) / "bo_result.json", "w") as f:
        json.dump(result, f, indent=2)

    logger.info("BO done: best_reward=%.6f, total_evals=%d",
                result["best_reward"], result["total_evals"])
    return result


def main() -> None:
    ps = argparse.ArgumentParser(description="Bayesian Optimization for waveform optimization")
    ps.add_argument("--config", type=str, required=True)
    args = ps.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    run_bo(config)


if __name__ == "__main__":
    main()
