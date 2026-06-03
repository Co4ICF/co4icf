"""WaveformEnv: one-shot Gymnasium environment for laser waveform optimization.

Contextual-bandit style: observation = [target_density, energy_budget],
action = latent vector z, reward = peak_density - energy_penalty.
Pipeline: z -> VAE decoder -> waveform -> surrogate -> physics -> reward.
"""

import logging
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from omegaconf import OmegaConf

from src.co4icf.pipeline.schema import GLOBAL_SCALE

logger = logging.getLogger(__name__)


class WaveformEnv(gym.Env):
    """One-shot waveform optimization environment for PPO."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        # ── Decoder (VAE) ──────────────────────────────────────────────
        decoder_ckpt: str,
        latent_dim: int = 10,
        decoder_config: str | None = None,
        # ── Surrogate ──────────────────────────────────────────────────
        surrogate_ckpt: str = "",
        surrogate_config: str = "",
        # ── Reward ─────────────────────────────────────────────────────
        energy_threshold: float = 2.129e22,
        energy_penalty: float = 1e-19,
        target_density_range: tuple[float, float] = (0.5, 1.0),
        energy_budget_range: tuple[float, float] = (0.8, 1.0),
        # ── Target params ──────────────────────────────────────────────
        r1: float = 0.05204,
        r2: float = 0.007009,
        r3: float = 0.001796,
        # ── Device ─────────────────────────────────────────────────────
        device: str = "cpu",
        # ── Waveform recording ─────────────────────────────────────────
        waveform_record_enabled: bool = False,
        time_grid_h5: str | None = None,
        training_source: str = "ppo",
    ):
        super().__init__()

        self.latent_dim = latent_dim
        self.energy_threshold = float(energy_threshold)
        self.energy_penalty = float(energy_penalty)
        self.target_density_range = target_density_range
        self.energy_budget_range = energy_budget_range
        self.device = device
        self.r1, self.r2, self.r3 = float(r1), float(r2), float(r3)
        self.waveform_record_enabled = waveform_record_enabled
        self.training_source = training_source
        self.surrogate_ckpt = str(surrogate_ckpt)

        # ── Observation / action spaces ────────────────────────────────
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=-3.0, high=3.0, shape=(self.latent_dim,), dtype=np.float32,
        )

        # ── Load decoder (from co4icf.vae) ─────────────────────────────
        self._load_decoder(decoder_ckpt, decoder_config)

        # ── Load surrogate ─────────────────────────────────────────────
        self._load_surrogate(surrogate_ckpt, surrogate_config)

        # ── Time grid for waveform recording ───────────────────────────
        self.time_grid: np.ndarray | None = None
        if waveform_record_enabled and time_grid_h5:
            self.time_grid = self._load_time_grid(time_grid_h5)

        # ── Internal state ─────────────────────────────────────────────
        self.target_density = 0.0
        self.energy_budget = 0.0

    # ── Model loading ──────────────────────────────────────────────────

    def _load_decoder(self, ckpt_path: str, config_path: str | None) -> None:
        from src.co4icf.vae.utils import build_model, load_checkpoint_weights

        ckpt_path = self._resolve_path(ckpt_path)
        if config_path is None:
            config_path = str(Path(ckpt_path).parent / ".hydra" / "config.yaml")
        cfg = OmegaConf.load(config_path)

        self.decoder = build_model(cfg.model)
        load_checkpoint_weights(self.decoder, str(ckpt_path), torch.device(self.device))
        self.decoder.eval()

        # Metadata for denormalization
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        self.wf_mean = self._to_numpy(ckpt.get("wf_mean"))
        self.wf_std = self._to_numpy(ckpt.get("wf_std"))
        self.wf_max = self._to_numpy(ckpt.get("waveform_max"))
        self.wf_min = self._to_numpy(ckpt.get("waveform_min", 0.0))
        self.standardize_method = ckpt.get("standardize_method", "zscore")

        self._waveform_dim = cfg.model.input_dim
        self._decoder_cfg = cfg.model
        logger.info("Loaded decoder from %s (latent=%d, dim=%d)",
                     ckpt_path, cfg.model.latent_dim, self._waveform_dim)

    def _load_surrogate(self, ckpt_path: str, config_path: str) -> None:
        from src.co4icf.surrogate.train_utils import build_model

        ckpt_path = self._resolve_path(ckpt_path)
        config_path = self._resolve_path(config_path)
        cfg = OmegaConf.load(config_path)

        self.surrogate = build_model(cfg.model)
        device_obj = torch.device(self.device)
        checkpoint = torch.load(str(ckpt_path), map_location=device_obj, weights_only=False)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            if "ema_state_dict" in checkpoint:
                self.surrogate.load_state_dict(checkpoint["ema_state_dict"])
            else:
                self.surrogate.load_state_dict(checkpoint["model_state_dict"])
        else:
            self.surrogate.load_state_dict(checkpoint)
        self.surrogate.to(device_obj).eval()

        # Target quantities from config or default
        self.surrogate_target_quantities = tuple(
            cfg.data.get("target_quantities", [
                "new_ablation_mass_avg_density",
                "new_ablation_mass_avg_velocity",
                "new_ablation_mass_avg_temperature",
                "ablation_boundary",
                "new_ablation_boundary_radius",
            ])
        )
        self._surrogate_cfg = cfg
        logger.info("Loaded surrogate from %s", ckpt_path)

    def reload_surrogate(self, new_ckpt_path: str) -> None:
        """Hot-reload surrogate model (used by calibration callback)."""
        device_obj = torch.device(self.device)
        checkpoint = torch.load(new_ckpt_path, map_location=device_obj, weights_only=False)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            if "ema_state_dict" in checkpoint:
                self.surrogate.load_state_dict(checkpoint["ema_state_dict"])
            else:
                self.surrogate.load_state_dict(checkpoint["model_state_dict"])
        else:
            self.surrogate.load_state_dict(checkpoint)
        self.surrogate.eval()
        self.surrogate_ckpt = new_ckpt_path
        logger.info("Reloaded surrogate from %s", new_ckpt_path)

    # ── Gymnasium interface ────────────────────────────────────────────

    def reset(
        self, *, seed: int | None = None, options: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        if options and "target_density" in options:
            self.target_density = float(options["target_density"])
        else:
            self.target_density = self.np_random.uniform(*self.target_density_range)
        if options and "energy_budget" in options:
            self.energy_budget = float(options["energy_budget"])
        else:
            self.energy_budget = self.np_random.uniform(*self.energy_budget_range)
        return np.array([self.target_density, self.energy_budget], dtype=np.float32), {}

    def step(
        self, action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        waveform = self._decode_action(action)
        # waveform is in TW (schema v2), multiply by 1e19 for physical units (erg/s)
        waveform_phys = waveform * 1e19

        target_params = np.array([self.r1, self.r2, self.r3], dtype=np.float32)
        physics = self._predict_physics(waveform_phys, target_params)

        peak_density = np.max(physics)
        energy = np.sum(waveform_phys)

        reward = peak_density * 1e-3
        energy_violation = max(0.0, energy - self.energy_threshold)
        if energy_violation > 0:
            reward -= self.energy_penalty * energy_violation

        info = {
            "peak_density_raw": float(peak_density),
            "reward_normalized": float(reward),
            "energy": float(energy),
            "energy_violation": float(energy_violation),
            "target_density": float(self.target_density),
            "energy_budget": float(self.energy_budget),
        }

        if self.waveform_record_enabled and self.time_grid is not None:
            info["waveform_record"] = {
                "waveform": waveform_phys.copy(),
                "target_params": target_params.copy(),
                "time_grid": self.time_grid,
                "training_source": self.training_source,
            }

        obs = np.array([self.target_density, self.energy_budget], dtype=np.float32)
        return obs, reward, True, False, info

    # ── Internal helpers ───────────────────────────────────────────────

    def _decode_action(self, action: np.ndarray) -> np.ndarray:
        """z -> VAE decoder -> waveform in TW (schema v2)."""
        z = torch.from_numpy(action).float().to(self.device)
        if z.ndim == 1:
            z = z.unsqueeze(0)

        with torch.no_grad():
            # Handle different VAE return signatures
            out = self.decoder.decode(z)
            if isinstance(out, tuple):
                wf = out[0]
            else:
                wf = out
            wf = wf.cpu().numpy()[0]

        # Denormalize from standardized space
        if self.wf_mean is not None and self.wf_std is not None:
            wf = wf * self.wf_std + self.wf_mean

        upper = self.wf_max if self.wf_max is not None else np.inf
        wf = np.clip(wf, 0.0, upper)
        return wf

    def _predict_physics(
        self, waveform: np.ndarray, target_params: np.ndarray,
    ) -> np.ndarray:
        """Run surrogate and extract new_ablation_mass_avg_density."""
        scale = GLOBAL_SCALE
        s_laser = float(scale.get("LPOWER", 1.0) or 1.0)
        s_target = float(scale.get("TARGET", 1.0) or 1.0)

        waveform = np.asarray(waveform, dtype=np.float32).reshape(-1)
        target_params = np.asarray(target_params, dtype=np.float32).reshape(-1)

        laser = waveform / s_laser
        target = target_params / s_target
        x = torch.from_numpy(
            np.concatenate([laser, target]).astype(np.float32),
        ).float().to(self.device)
        if x.ndim == 1:
            x = x.unsqueeze(0)

        with torch.no_grad():
            y_pred = self.surrogate(x).detach().cpu().numpy().reshape(-1)

        waveform_dim = waveform.size
        target_quantities = self.surrogate_target_quantities
        density_key = "new_ablation_mass_avg_density"

        if density_key in target_quantities:
            idx = list(target_quantities).index(density_key)
            offset = idx * waveform_dim
            s_q = float(scale.get(density_key, 1.0) or 1.0)
            return y_pred[offset:offset + waveform_dim] * s_q

        # Fallback: first quantity
        s_q = float(scale.get(target_quantities[0], 1.0) or 1.0)
        return y_pred[:waveform_dim] * s_q

    @staticmethod
    def _load_time_grid(h5_file: str) -> np.ndarray:
        import h5py

        h5_file = WaveformEnv._resolve_path(h5_file)
        with h5py.File(h5_file, "r") as f:
            shots = f["shots"]
            first_key = sorted(shots.keys())[0]
            return np.asarray(shots[first_key]["TIME"][...], dtype=np.float32)

    @staticmethod
    def _resolve_path(path_str: str) -> str:
        p = Path(path_str.strip())
        if p.is_absolute():
            return str(p)
        cwd_candidate = (Path.cwd() / p).resolve()
        if cwd_candidate.exists():
            return str(cwd_candidate)
        return str(p)

    @staticmethod
    def _to_numpy(x) -> np.ndarray | None:
        if x is None:
            return None
        if isinstance(x, torch.Tensor):
            return x.cpu().numpy()
        if isinstance(x, (int, float)):
            return np.array(x)
        return np.asarray(x)

    def render(self):
        pass

    def close(self):
        pass
