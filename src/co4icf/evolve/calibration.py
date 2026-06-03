"""CalibrationManager: sample -> MULTI -> finetune surrogate.

Workflow per calibration round:
1. Sample waveforms from current PPO policy (on-policy + perturbation)
2. Write waveforms to H5 v2 file
3. Run MULTI batch simulation via co4icf.pipeline.simu
4. Parse fort.10 -> H5 v2 via fort10_reader
5. Finetune surrogate with H5Dataset
6. Return new surrogate checkpoint path
"""

import logging
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from omegaconf import OmegaConf

from src.co4icf.pipeline.schema import GLOBAL_SCALE, QUANTITY_DEFS, SCHEMA_VERSION

logger = logging.getLogger(__name__)


class CalibrationManager:
    """Manages PPO training calibration: sample -> MULTI -> finetune."""

    def __init__(
        self,
        env,
        calibration_dir: str | Path,
        # ── Sampling ───────────────────────────────────────────────────
        n_samples: int = 128,
        on_policy_ratio: float = 0.8,
        perturbation_std: float = 0.3,
        # ── MULTI ──────────────────────────────────────────────────────
        multi_workers: int = 1,
        multi_timeout: int = 300,
        # ── Finetune ───────────────────────────────────────────────────
        finetune_epochs: int = 50,
        finetune_lr: float = 3e-6,
        finetune_batch_size: int = 64,
        finetune_patience: int = 30,
        finetune_max_grad_norm: float = 0.3,
        # ── Peak error logging ─────────────────────────────────────────
        peak_error_enabled: bool = False,
    ):
        self.env = env
        self.calibration_dir = Path(calibration_dir)
        self.calibration_dir.mkdir(parents=True, exist_ok=True)
        self.calibration_count = 0

        self.n_samples = n_samples
        self.on_policy_ratio = on_policy_ratio
        self.perturbation_std = perturbation_std
        self.multi_workers = multi_workers
        self.multi_timeout = multi_timeout
        self.finetune_epochs = finetune_epochs
        self.finetune_lr = finetune_lr
        self.finetune_batch_size = finetune_batch_size
        self.finetune_patience = finetune_patience
        self.finetune_max_grad_norm = finetune_max_grad_norm
        self.peak_error_enabled = peak_error_enabled

        # Fixed target params from env
        self.target_params = np.array(
            [env.r1, env.r2, env.r3], dtype=np.float32,
        )

    # ── Sampling ───────────────────────────────────────────────────────

    def sample_waveforms(self, model) -> tuple[np.ndarray, np.ndarray]:
        """Sample waveforms from current PPO policy.

        Returns:
            waveforms: (n_samples, waveform_dim) in physical units (erg/s)
            latent_z: (n_samples, latent_dim) latent codes
        """
        n_on_policy = int(self.n_samples * self.on_policy_ratio)
        n_perturb = self.n_samples - n_on_policy

        # On-policy samples
        obs = np.random.uniform(
            self.env.observation_space.low,
            self.env.observation_space.high,
            size=(n_on_policy, self.env.observation_space.shape[0]),
        ).astype(np.float32)
        actions, _ = model.predict(obs, deterministic=False)

        all_z = [actions]
        all_waveforms = []
        for a in actions:
            all_waveforms.append(self.env._decode_action(a))

        # Perturbation samples
        if n_perturb > 0:
            base_idx = np.random.choice(len(actions), size=n_perturb, replace=True)
            base_z = actions[base_idx]
            noise = np.random.normal(0, self.perturbation_std, size=base_z.shape).astype(np.float32)
            perturbed_z = np.clip(base_z + noise, self.env.action_space.low, self.env.action_space.high)
            all_z.append(perturbed_z)
            for a in perturbed_z:
                all_waveforms.append(self.env._decode_action(a))

        latent_z = np.concatenate(all_z, axis=0)
        # waveform is in TW (from decoder), convert to erg/s for compatibility
        waveforms = np.array(all_waveforms, dtype=np.float32) * 1e19
        return waveforms, latent_z

    # ── Write H5 v2 ────────────────────────────────────────────────────

    def _write_waveforms_h5(self, waveforms: np.ndarray, h5_path: Path) -> Path:
        """Write sampled waveforms to H5 v2 file for MULTI consumption.

        waveforms: (n, waveform_dim) in erg/s — converted to TW for v2 storage.
        """
        h5_path.parent.mkdir(parents=True, exist_ok=True)
        time_def = QUANTITY_DEFS.get("TIME")
        lpower_def = QUANTITY_DEFS.get("LPOWER")
        target_def = QUANTITY_DEFS.get("TARGET")

        time_grid = np.arange(-6.0, 2.0, 0.05, dtype=np.float32)

        with h5py.File(h5_path, "w") as f:
            # Schema group
            schema_grp = f.create_group("schema")
            schema_grp.attrs["version"] = SCHEMA_VERSION
            schema_grp.attrs["source"] = "calibration_sample"
            for qname in ("TIME", "LPOWER", "TARGET"):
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

            for i in range(waveforms.shape[0]):
                key = f"gen_{i + 1:06d}"
                shot = shots_grp.create_group(key)
                shot.attrs["source"] = "calibration"

                # TIME (ns)
                ds_t = shot.create_dataset("TIME", data=time_grid, compression="gzip", compression_opts=6)
                if time_def:
                    ds_t.attrs["unit"] = time_def.unit
                    ds_t.attrs["description"] = time_def.description

                # LPOWER: erg/s → TW for v2 storage
                lpower_tw = waveforms[i] / 1e19
                ds_l = shot.create_dataset("LPOWER", data=lpower_tw.astype(np.float32), compression="gzip", compression_opts=6)
                if lpower_def:
                    ds_l.attrs["unit"] = lpower_def.unit
                    ds_l.attrs["description"] = lpower_def.description

                # TARGET (cm)
                ds_tgt = shot.create_dataset("TARGET", data=self.target_params, compression="gzip", compression_opts=6)
                if target_def:
                    ds_tgt.attrs["unit"] = target_def.unit
                    ds_tgt.attrs["description"] = target_def.description

        logger.info("Wrote %d calibration waveforms -> %s", waveforms.shape[0], h5_path)
        return h5_path

    # ── Run MULTI ──────────────────────────────────────────────────────

    def _run_multi(self, h5_path: Path) -> dict:
        """Run MULTI batch simulation via co4icf.pipeline.simu."""
        from src.co4icf.pipeline.simu import run_batch_simulation

        return run_batch_simulation(
            h5_file=str(h5_path),
            max_workers=self.multi_workers,
            task_name=f"calib_{self.calibration_count}",
        )

    # ── Parse fort10 -> H5 ─────────────────────────────────────────────

    def _parse_fort10(self) -> Path:
        """Run fort10_reader to convert MULTI output to H5 v2."""
        import src.fort10_reader as fort10_reader

        fort10_reader.fort10_reader()
        # Default output path from fort10_reader
        output_path = Path("data/simu/fort10.h5")
        if not output_path.exists():
            # Try to find it
            candidates = list(Path("data/simu").glob("fort10*.h5"))
            if candidates:
                output_path = candidates[0]
        return output_path

    # ── Peak error metrics ─────────────────────────────────────────────

    def _batch_predict_density(
        self, waveforms: np.ndarray, surrogate_ckpt: str,
    ) -> np.ndarray:
        """Predict new_ablation_mass_avg_density for a batch of waveforms."""
        from src.co4icf.surrogate.train_utils import build_model

        device = torch.device(self.env.device)
        cfg = self.env._surrogate_cfg
        surrogate = build_model(cfg.model)

        checkpoint = torch.load(surrogate_ckpt, map_location=device, weights_only=False)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            if "ema_state_dict" in checkpoint:
                surrogate.load_state_dict(checkpoint["ema_state_dict"])
            else:
                surrogate.load_state_dict(checkpoint["model_state_dict"])
        else:
            surrogate.load_state_dict(checkpoint)
        surrogate.to(device).eval()

        scale = GLOBAL_SCALE
        s_laser = float(scale.get("LPOWER", 1.0) or 1.0)
        s_target = float(scale.get("TARGET", 1.0) or 1.0)

        batch_size = waveforms.shape[0]
        waveform_dim = waveforms.shape[1]

        laser = waveforms / s_laser
        target = np.tile(self.target_params / s_target, (batch_size, 1))
        x = torch.from_numpy(
            np.concatenate([laser, target], axis=1).astype(np.float32),
        ).to(device)

        with torch.no_grad():
            y_pred = surrogate(x).detach().cpu().numpy()

        target_quantities = self.env.surrogate_target_quantities
        density_key = "new_ablation_mass_avg_density"
        if density_key in target_quantities:
            idx = list(target_quantities).index(density_key)
            offset = idx * waveform_dim
            s_q = float(scale.get(density_key, 1.0) or 1.0)
            return y_pred[:, offset:offset + waveform_dim] * s_q

        s_q = float(scale.get(target_quantities[0], 1.0) or 1.0)
        return y_pred[:, :waveform_dim] * s_q

    def _load_ground_truth(self, h5_path: Path) -> tuple[np.ndarray, np.ndarray]:
        """Load new_ablation_mass_avg_density and LPOWER from calibration H5."""
        density_arrays = []
        waveform_arrays = []

        with h5py.File(h5_path, "r") as f:
            shots = f["shots"] if "shots" in f else f
            for key in sorted(shots.keys()):
                shot = shots[key]
                # v2: flat; v1: physical_quantities/
                grp = shot["physical_quantities"] if "physical_quantities" in shot else shot
                if "new_ablation_mass_avg_density" not in grp:
                    continue
                density = np.asarray(grp["new_ablation_mass_avg_density"][...], dtype=np.float32).reshape(-1)
                lpower = np.asarray(grp["LPOWER"][...], dtype=np.float32).reshape(-1)
                density_arrays.append(density)
                # LPOWER is in TW in v2, convert to erg/s for surrogate input
                is_v2 = "schema" in f and f["schema"].attrs.get("version") == "2.0"
                lpower_val = lpower * 1e19 if is_v2 else lpower
                waveform_arrays.append(lpower_val)

        if not density_arrays:
            raise ValueError(f"No valid density data in {h5_path}")

        return np.array(density_arrays, dtype=np.float32), np.array(waveform_arrays, dtype=np.float32)

    def _calculate_peak_errors(
        self, multi_density: np.ndarray, surrogate_density: np.ndarray,
    ) -> dict[str, float]:
        multi_peaks = np.max(multi_density, axis=1)
        surrogate_peaks = np.max(surrogate_density, axis=1)
        peak_errors = np.abs(multi_peaks - surrogate_peaks)
        relative_errors = np.zeros_like(peak_errors)
        mask = multi_peaks > 1e-10
        relative_errors[mask] = (peak_errors[mask] / multi_peaks[mask]) * 100.0
        return {
            "mean_absolute_peak_error": float(np.mean(peak_errors)),
            "mean_relative_peak_error": float(np.mean(relative_errors)),
            "max_peak_error": float(np.max(peak_errors)),
            "multi_peak_mean": float(np.mean(multi_peaks)),
            "surrogate_peak_mean": float(np.mean(surrogate_peaks)),
        }

    # ── Finetune surrogate ─────────────────────────────────────────────

    def finetune_surrogate(
        self,
        h5_path: str | Path,
        old_ckpt: str,
    ) -> tuple[str, dict[str, Any]]:
        """Finetune surrogate with calibration H5 data using H5Dataset."""
        from torch.utils.data import DataLoader, random_split

        from src.co4icf.surrogate.dataset.h5dataset import H5Dataset
        from src.co4icf.surrogate.losses import MSELossWithPhysics
        from src.co4icf.surrogate.train_utils import build_model
        from src.co4icf.surrogate.trainer_mlp import MLPTrainer

        cfg = OmegaConf.load(self.env._surrogate_cfg)

        # Build dataset from H5
        dataset = H5Dataset(
            h5_path=str(h5_path),
            target_quantities=list(self.env.surrogate_target_quantities),
        )
        total = len(dataset)
        val_size = max(1, int(0.15 * total))
        train_size = total - val_size
        train_ds, val_ds = random_split(dataset, [train_size, val_size])

        train_loader = DataLoader(train_ds, batch_size=self.finetune_batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=self.finetune_batch_size, shuffle=False)

        # Load model from old checkpoint
        model = build_model(cfg.model)
        device_obj = torch.device(self.env.device)
        checkpoint = torch.load(old_ckpt, map_location=device_obj, weights_only=False)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)

        # Override config for finetune
        cfg.optim.epochs = self.finetune_epochs
        cfg.optim.learning_rate = self.finetune_lr
        cfg.optim.patience = self.finetune_patience
        cfg.optim.max_grad_norm = self.finetune_max_grad_norm
        cfg.logging = OmegaConf.create({"backend": None})
        cfg.exporter = OmegaConf.create({
            "eval_interval": 1,
            "save_interval": 1,
            "keep_last_n_checkpoints": 0,
            "save_best": True,
            "out_dir": str(self.calibration_dir),
        })

        criterion = MSELossWithPhysics(config=cfg)
        trainer = MLPTrainer(
            model=model,
            criterion=criterion,
            train_loader=train_loader,
            val_loader=val_loader,
            omega_args=cfg,
        )
        results = trainer.train()

        new_ckpt = str(self.calibration_dir / "best_model.pth")
        finetune_results = {
            "best_val_loss": results.get("best_val_loss", float("inf")),
            "actual_epochs": results.get("actual_epochs", 0),
        }
        return new_ckpt, finetune_results

    # ── Full calibration cycle ─────────────────────────────────────────

    def calibrate(self, model) -> tuple[str, dict[str, Any]]:
        """Execute one complete calibration cycle.

        Returns (new_ckpt_path, calibration_metrics).
        """
        logger.info("=== Calibration #%d ===", self.calibration_count)
        start_time = time.time()
        metrics: dict[str, Any] = {}

        # 1. Sample waveforms
        waveforms, latent_z = self.sample_waveforms(model)
        metrics["n_samples"] = waveforms.shape[0]

        # 2. Write to H5 v2
        h5_path = self.calibration_dir / f"waveform_{self.calibration_count}.h5"
        self._write_waveforms_h5(waveforms, h5_path)

        # 3. Run MULTI
        sim_start = time.time()
        self._run_multi(h5_path)
        metrics["simulation_time"] = time.time() - sim_start

        # 4. Parse fort10 -> H5 v2
        result_h5 = self._parse_fort10()

        # 5. Peak error before finetune
        peak_errors_before = None
        multi_density = None
        multi_waveforms = None
        if self.peak_error_enabled and result_h5.exists():
            try:
                multi_density, multi_waveforms = self._load_ground_truth(result_h5)
                surrogate_density = self._batch_predict_density(
                    multi_waveforms, self.env.surrogate_ckpt,
                )
                peak_errors_before = self._calculate_peak_errors(multi_density, surrogate_density)
                metrics["peak_error_before"] = peak_errors_before
            except Exception as e:
                logger.error("Peak error before finetune failed: %s", e)

        # 6. Finetune surrogate
        if result_h5.exists():
            new_ckpt, finetune_results = self.finetune_surrogate(
                result_h5, self.env.surrogate_ckpt,
            )
            metrics["finetune_time"] = time.time() - start_time - metrics.get("simulation_time", 0)
            metrics["best_val_loss"] = finetune_results.get("best_val_loss", float("inf"))
            self.env.surrogate_ckpt = new_ckpt
        else:
            new_ckpt = self.env.surrogate_ckpt
            logger.warning("No MULTI result H5 found, skipping finetune")

        # 7. Peak error after finetune
        if self.peak_error_enabled and peak_errors_before and multi_density is not None:
            try:
                surrogate_density_new = self._batch_predict_density(
                    multi_waveforms, new_ckpt,
                )
                peak_errors_after = self._calculate_peak_errors(multi_density, surrogate_density_new)
                metrics["peak_error_after"] = peak_errors_after
                metrics["peak_error_improvement"] = (
                    peak_errors_before["mean_absolute_peak_error"]
                    - peak_errors_after["mean_absolute_peak_error"]
                )
            except Exception as e:
                logger.error("Peak error after finetune failed: %s", e)

        metrics["total_time"] = time.time() - start_time
        self.calibration_count += 1
        logger.info("Calibration #%d done in %.1fs, ckpt=%s",
                     self.calibration_count, metrics["total_time"], new_ckpt)
        return new_ckpt, metrics
