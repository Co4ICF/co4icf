"""PPO training for laser waveform optimization.

Usage:
    icf-train-ppo --config src/co4icf/evolve/configs/ppo_phase2.yaml
"""

import argparse
import logging
from pathlib import Path

import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env

from src.co4icf.evolve.callbacks import CalibrationCallback, WaveformWriterCallback
from src.co4icf.evolve.env import WaveformEnv

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(name)s %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main() -> None:
    ps = argparse.ArgumentParser(description="PPO training for waveform optimization")
    ps.add_argument("--config", type=str, required=True, help="Path to YAML config")
    args = ps.parse_args()

    config = load_config(args.config)
    env_cfg = config["env"]
    ppo_cfg = config["ppo"]
    train_cfg = config["training"]
    calib_cfg = config.get("calibration", {})
    writer_cfg = config.get("waveform_writer", {})

    # Directories
    for key in ("log_dir", "checkpoint_dir"):
        if key in train_cfg:
            Path(train_cfg[key]).mkdir(parents=True, exist_ok=True)
    if "monitor_dir" in train_cfg:
        Path(train_cfg["monitor_dir"]).mkdir(parents=True, exist_ok=True)

    # Vectorized envs
    env = make_vec_env(
        WaveformEnv,
        n_envs=train_cfg["n_envs"],
        seed=train_cfg.get("seed", 42),
        env_kwargs=env_cfg,
        monitor_dir=train_cfg.get("monitor_dir"),
    )
    logger.info("Created %d parallel envs (obs=%s, act=%s)",
                train_cfg["n_envs"], env.observation_space, env.action_space)

    # PPO model
    device = ppo_cfg.get("device", env_cfg.get("device", "auto"))
    model = PPO(
        "MlpPolicy",
        env,
        n_steps=ppo_cfg["n_steps"],
        batch_size=ppo_cfg["batch_size"],
        n_epochs=ppo_cfg["n_epochs"],
        learning_rate=ppo_cfg["learning_rate"],
        ent_coef=ppo_cfg["ent_coef"],
        clip_range=ppo_cfg["clip_range"],
        gamma=ppo_cfg["gamma"],
        gae_lambda=ppo_cfg["gae_lambda"],
        vf_coef=ppo_cfg["vf_coef"],
        max_grad_norm=ppo_cfg["max_grad_norm"],
        verbose=train_cfg.get("verbose", 1),
        device=device,
        policy_kwargs={"net_arch": ppo_cfg.get("policy_net_arch", [64, 64])},
    )
    logger.info("PPO initialized on %s", model.device)

    # Callbacks
    callbacks = []

    checkpoint_cb = CheckpointCallback(
        save_freq=train_cfg.get("save_freq", 5000),
        save_path=train_cfg["checkpoint_dir"],
        name_prefix="ppo_waveform",
        verbose=1,
    )
    callbacks.append(checkpoint_cb)

    # Calibration (phase 2)
    if calib_cfg.get("enabled", False):
        from src.co4icf.evolve.calibration import CalibrationManager

        calib_env = WaveformEnv(**env_cfg)
        calib_manager = CalibrationManager(
            env=calib_env,
            calibration_dir=calib_cfg.get("surrogate_calibration_dir", "./calibration_data"),
            n_samples=calib_cfg.get("n_samples", 128),
            on_policy_ratio=calib_cfg.get("on_policy_ratio", 0.8),
            perturbation_std=calib_cfg.get("perturbation_std", 0.3),
            multi_workers=calib_cfg.get("multi_workers", 1),
            finetune_epochs=calib_cfg.get("finetune_epochs", 50),
            finetune_lr=calib_cfg.get("finetune_lr", 3e-6),
            finetune_batch_size=calib_cfg.get("finetune_batch_size", 64),
            finetune_patience=calib_cfg.get("finetune_patience", 30),
            finetune_max_grad_norm=calib_cfg.get("finetune_max_grad_norm", 0.3),
            peak_error_enabled=calib_cfg.get("peak_error_enabled", False),
        )
        calibration_cb = CalibrationCallback(
            calibration_manager=calib_manager,
            frequency_updates=calib_cfg.get("frequency_updates", 3),
            n_steps=ppo_cfg["n_steps"],
        )
        callbacks.append(calibration_cb)
        logger.info("Calibration enabled: every %d updates", calib_cfg.get("frequency_updates", 3))

    # Waveform writer
    if writer_cfg.get("enabled", False):
        writer_cb = WaveformWriterCallback(
            h5_path=writer_cfg["h5_path"],
            flush_freq=writer_cfg.get("flush_freq", 100),
            save_every=writer_cfg.get("save_every", 10),
        )
        callbacks.append(writer_cb)
        logger.info("Waveform writer enabled: %s", writer_cfg["h5_path"])

    # Train
    logger.info("Starting PPO training: %d timesteps", train_cfg["total_timesteps"])
    model.learn(
        total_timesteps=train_cfg["total_timesteps"],
        callback=callbacks,
        progress_bar=True,
    )

    # Save
    final_path = Path(train_cfg["checkpoint_dir"]) / "ppo_waveform_final"
    model.save(str(final_path))
    logger.info("Final model saved to %s", final_path)
    env.close()


if __name__ == "__main__":
    main()
