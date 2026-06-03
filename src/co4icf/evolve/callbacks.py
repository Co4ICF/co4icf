"""SB3 callbacks for co-evolving training.

CalibrationCallback: triggers CalibrationManager every N policy updates.
WaveformWriterCallback: records PPO waveforms to H5 v2 file.
"""

import logging
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from src.co4icf.pipeline.schema import QUANTITY_DEFS, SCHEMA_VERSION

logger = logging.getLogger(__name__)


class CalibrationCallback(BaseCallback):
    """Trigger surrogate calibration every N policy updates, then hot-reload."""

    def __init__(
        self,
        calibration_manager,
        frequency_updates: int,
        n_steps: int,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.calibration_manager = calibration_manager
        self.frequency_updates = frequency_updates
        self.n_steps = n_steps
        self.last_calibration_timestep = 0
        self.num_calibrations = 0

    def _on_step(self) -> bool:
        timesteps_since = self.num_timesteps - self.last_calibration_timestep
        updates_since = timesteps_since / (self.training_env.num_envs * self.n_steps)
        if updates_since >= self.frequency_updates:
            self._trigger_calibration()
            self.last_calibration_timestep = self.num_timesteps
        return True

    def _trigger_calibration(self):
        self.num_calibrations += 1
        if self.verbose > 0:
            logger.info("Calibration #%d at timestep %d", self.num_calibrations, self.num_timesteps)

        try:
            new_ckpt, calib_metrics = self.calibration_manager.calibrate(self.model)
            self._reload_surrogate(new_ckpt)

            if self.verbose > 0:
                logger.info("Calibration #%d done, ckpt=%s", self.num_calibrations, new_ckpt)
        except Exception as e:
            logger.error("Calibration #%d failed: %s", self.num_calibrations, e)

    def _reload_surrogate(self, new_ckpt_path: str):
        vec_env = self.training_env
        if isinstance(vec_env, DummyVecEnv):
            for env_wrapper in vec_env.envs:
                current = env_wrapper
                while hasattr(current, "env"):
                    current = current.env
                if hasattr(current, "reload_surrogate"):
                    current.reload_surrogate(new_ckpt_path)
        elif isinstance(vec_env, SubprocVecEnv):
            vec_env.env_method("reload_surrogate", new_ckpt_path)
        else:
            try:
                vec_env.env_method("reload_surrogate", new_ckpt_path)
            except Exception as e:
                logger.error("Failed to reload surrogate: %s", e)

    def _on_training_start(self) -> None:
        if self.verbose > 0:
            freq_ts = self.frequency_updates * self.n_steps * self.training_env.num_envs
            logger.info("CalibrationCallback: every %d updates (~%d timesteps)",
                        self.frequency_updates, freq_ts)


class WaveformWriterCallback(BaseCallback):
    """Record PPO waveforms to H5 v2 file for later analysis."""

    def __init__(
        self,
        h5_path: str,
        flush_freq: int = 100,
        save_every: int = 10,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.h5_path = h5_path
        self.flush_freq = flush_freq
        self.save_every = save_every  # only save 1/save_every of waveforms
        self.buffer: list[dict[str, Any]] = []
        self.next_gen_id = self._get_max_id() + 1
        self._step_counter = 0

        Path(h5_path).parent.mkdir(parents=True, exist_ok=True)

    def _get_max_id(self) -> int:
        if not Path(self.h5_path).exists():
            return 0
        try:
            with h5py.File(self.h5_path, "r") as f:
                if "shots" not in f:
                    return 0
                max_id = 0
                for key in f["shots"].keys():
                    if key.startswith("gen_"):
                        try:
                            max_id = max(max_id, int(key.split("_", 1)[1]))
                        except (ValueError, IndexError):
                            continue
                return max_id
        except OSError:
            return 0

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            if "waveform_record" in info:
                self._step_counter += 1
                if self._step_counter % self.save_every != 0:
                    continue
                rec = info["waveform_record"]
                self.buffer.append({
                    "waveform": rec["waveform"] / 1e19,  # erg/s -> TW for v2
                    "target_params": rec["target_params"],
                    "time_grid": rec["time_grid"],
                    "source": rec["training_source"],
                    "step": self.num_timesteps,
                })

        if len(self.buffer) >= self.flush_freq:
            self._flush_buffer()
        return True

    def _flush_buffer(self):
        if not self.buffer:
            return

        time_def = QUANTITY_DEFS.get("TIME")
        lpower_def = QUANTITY_DEFS.get("LPOWER")
        target_def = QUANTITY_DEFS.get("TARGET")

        with h5py.File(self.h5_path, "a") as f:
            # Ensure v2 schema on first write
            if "schema" not in f:
                schema_grp = f.create_group("schema")
                schema_grp.attrs["version"] = SCHEMA_VERSION
                schema_grp.attrs["source"] = "ppo_waveform_writer"
                for qname in ("TIME", "LPOWER", "TARGET"):
                    qdef = QUANTITY_DEFS.get(qname)
                    if qdef:
                        q_grp = schema_grp.create_group(qname)
                        q_grp.attrs["type"] = qdef.shape_rule.value
                        q_grp.attrs["unit"] = qdef.unit
                        q_grp.attrs["description"] = qdef.description
                        if qdef.native_unit:
                            q_grp.attrs["native_unit"] = qdef.native_unit
                            q_grp.attrs["conversion_factor"] = qdef.conversion_factor
                f.attrs["schema_version"] = SCHEMA_VERSION

            if "shots" not in f:
                shots_grp = f.create_group("shots")
            else:
                shots_grp = f["shots"]

            for wf_data in self.buffer:
                key = f"gen_{self.next_gen_id:06d}"
                shot = shots_grp.create_group(key)
                shot.attrs["source"] = wf_data["source"]
                shot.attrs["ppo_timestep"] = int(wf_data["step"])

                # TIME (ns)
                ds_t = shot.create_dataset(
                    "TIME", data=np.asarray(wf_data["time_grid"], dtype=np.float32),
                    compression="gzip", compression_opts=6,
                )
                if time_def:
                    ds_t.attrs["unit"] = time_def.unit
                    ds_t.attrs["description"] = time_def.description

                # LPOWER (TW)
                ds_l = shot.create_dataset(
                    "LPOWER", data=np.asarray(wf_data["waveform"], dtype=np.float32),
                    compression="gzip", compression_opts=6,
                )
                if lpower_def:
                    ds_l.attrs["unit"] = lpower_def.unit
                    ds_l.attrs["description"] = lpower_def.description

                # TARGET (cm)
                ds_tgt = shot.create_dataset(
                    "TARGET", data=np.asarray(wf_data["target_params"], dtype=np.float32),
                    compression="gzip", compression_opts=6,
                )
                if target_def:
                    ds_tgt.attrs["unit"] = target_def.unit
                    ds_tgt.attrs["description"] = target_def.description

                # STEP as dataset
                shot.create_dataset("STEP", data=np.int64(wf_data["step"]))

                self.next_gen_id += 1

        if self.verbose > 0:
            logger.info("Flushed %d waveforms -> %s", len(self.buffer), self.h5_path)
        self.buffer.clear()

    def _on_training_end(self) -> None:
        self._flush_buffer()
        if self.verbose > 0:
            logger.info("Total waveforms saved: %d", self.next_gen_id - 1)
