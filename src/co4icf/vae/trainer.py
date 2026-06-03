import copy
import logging
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
import torch.optim as optim
import wandb
from omegaconf import DictConfig
from torch.utils.data import DataLoader
from tqdm import trange

from src.co4icf.vae.losses import swae_loss, tcvae_loss, vae_loss
from src.co4icf.vae.sample import sample_to_h5
from src.co4icf.vae.utils import get_model_params

logger = logging.getLogger(__name__)


class VAETrainer:
    """Trainer for VAE / ConvVAE / SWAE models."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        cfg: DictConfig,
    ):
        self.cfg = cfg
        self.model_name = cfg.model.name.lower()
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader

        optim_cfg = cfg.optim
        self.epochs = int(optim_cfg.get("epochs", 200))
        self.learning_rate = float(optim_cfg.get("learning_rate", 1e-3))
        self.beta = float(optim_cfg.get("beta", 1.0))
        self.beta_start = float(optim_cfg.get("beta_start", self.beta))
        self.beta_end = float(optim_cfg.get("beta_end", self.beta))
        self.beta_anneal_epochs = int(optim_cfg.get("beta_anneal_epochs", 0))
        self.patience = int(optim_cfg.get("patience", 200))
        self.max_grad_norm = float(optim_cfg.get("max_grad_norm", 1.0))

        # TCVAE-specific params
        self.alpha = float(optim_cfg.get("alpha", 1.0))
        self.beta_tc = float(optim_cfg.get("beta_tc", 5.0))
        self.gamma = float(optim_cfg.get("gamma", 1.0))
        self.cyclical_beta = bool(optim_cfg.get("cyclical_beta", False))
        self.cyclical_beta_cycles = int(optim_cfg.get("cyclical_beta_cycles", 4))
        self.cyclical_beta_ratio = float(optim_cfg.get("cyclical_beta_ratio", 0.8))

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)

        # LR scheduler
        scheduler_cfg = optim_cfg.get("scheduler", None)
        if scheduler_cfg == "cosine":
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=self.epochs, eta_min=1e-6)
        elif scheduler_cfg == "step":
            step_size = int(optim_cfg.get("step_size", 100))
            gamma = float(optim_cfg.get("gamma", 0.5))
            self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=step_size, gamma=gamma)
        else:
            self.scheduler = None

        # Logging
        logging_cfg = cfg.get("logging", {})
        self.use_wandb = logging_cfg.get("backend") == "wandb"
        self.wandb_config: Dict = {}
        if self.use_wandb:
            wandb_cfg = logging_cfg.get("wandb", {})
            self.wandb_config = {
                "project": wandb_cfg.get("project", "ICF_VAE"),
                "name": wandb_cfg.get("wandb_run_name", f"vae_{datetime.now().strftime('%Y%m%d_%H%M%S')}"),
                "mode": wandb_cfg.get("mode", "offline"),
                "notes": wandb_cfg.get("notes", ""),
            }

        # State
        self.best_val_loss = float("inf")
        self.best_model_state = None
        self.train_losses: list[float] = []
        self.val_losses: list[float] = []

    def _current_beta(self, epoch: int) -> float:
        if self.cyclical_beta:
            # Cyclical annealing: ramp from 0 to target_β over each cycle
            cycle_len = self.epochs / self.cyclical_beta_cycles
            cycle_pos = (epoch % cycle_len) / cycle_len
            if cycle_pos < self.cyclical_beta_ratio:
                # Ramp up
                t = cycle_pos / self.cyclical_beta_ratio
                return self.beta_tc * t
            else:
                # Hold at target
                return self.beta_tc
        if self.beta_anneal_epochs <= 0:
            return self.beta
        t = min(max(epoch, 0), self.beta_anneal_epochs) / max(self.beta_anneal_epochs, 1)
        return self.beta_start + (self.beta_end - self.beta_start) * t

    def _compute_loss(self, x: torch.Tensor, beta: float) -> tuple[torch.Tensor, Dict[str, float]]:
        if self.model_name == "tcvae":
            x_recon, z, mu, logvar = self.model(x)
            current_beta_tc = beta if self.cyclical_beta else self.beta_tc
            return tcvae_loss(x, x_recon, z, mu, logvar, alpha=self.alpha, beta_tc=current_beta_tc, gamma=self.gamma)
        elif self.model_name in ("swae", "convswae"):
            x_recon, z = self.model(x)
            return swae_loss(x, x_recon, z, n_projections=self.cfg.model.get("n_projections", 128), beta=beta)
        else:
            x_recon, mu, logvar = self.model(x)
            return vae_loss(x, x_recon, mu, logvar, beta=beta)

    @torch.no_grad()
    def validate(self) -> float:
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        if self.model_name == "tcvae":
            beta = self.beta_tc
        else:
            beta = self.beta_end if self.beta_anneal_epochs > 0 else self.beta

        for batch in self.val_loader:
            x = batch["waveform"].to(self.device)
            loss, _ = self._compute_loss(x, beta)
            total_loss += loss.item()
            num_batches += 1

        return total_loss / num_batches if num_batches > 0 else float("inf")

    def _save_best_ckpt(self, epoch: int, output_dir: Path) -> None:
        if self.best_model_state is None:
            return
        torch.save({
            "epoch": epoch,
            "model_state_dict": self.best_model_state,
            "best_val_loss": self.best_val_loss,
        }, output_dir / "best_model.pth")
        logger.info("Saved best_model.pth (val_loss=%.6f) at epoch %d", self.best_val_loss, epoch)

    def train(self) -> Dict:
        exporter_cfg = self.cfg.get("exporter", {})
        eval_interval = int(exporter_cfg.get("eval_interval", 1))
        save_interval = int(exporter_cfg.get("save_interval", 10))
        save_best = bool(exporter_cfg.get("save_best", True))
        output_dir = Path(exporter_cfg.get("out_dir", "ckpts/vae/debug"))
        output_dir.mkdir(parents=True, exist_ok=True)

        if self.use_wandb:
            wandb.init(**self.wandb_config)
            wandb.config.update({
                "epochs": self.epochs,
                "batch_size": self.train_loader.batch_size,
                "learning_rate": self.learning_rate,
                "model_name": self.model_name,
                "model_params": get_model_params(self.model),
            })

        patience_counter = 0
        num_updates = 0
        best_model_dirty = False  # True when best_model_state updated but not yet saved
        pbar = trange(self.epochs, desc="Train", unit="epoch")

        for epoch in pbar:
            self.model.train()
            beta = self._current_beta(epoch)
            epoch_loss = 0.0
            n_batches = 0

            for batch in self.train_loader:
                x = batch["waveform"].to(self.device)
                self.optimizer.zero_grad(set_to_none=True)
                loss, parts = self._compute_loss(x, beta)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1
                num_updates += 1

                if self.use_wandb and num_updates % 10 == 0:
                    log_dict = {"epoch": epoch + 1, "update": num_updates, "beta": beta, "train/loss": loss.item()}
                    for k, v in parts.items():
                        log_dict[f"train/{k}"] = v
                    wandb.log(log_dict, step=num_updates)

            avg_train_loss = epoch_loss / n_batches if n_batches > 0 else 0.0
            self.train_losses.append(avg_train_loss)

            if self.scheduler is not None:
                self.scheduler.step()

            # --- Eval (independent of save) ---
            val_loss = None
            should_eval = eval_interval and (epoch + 1) % eval_interval == 0
            should_save = save_interval and (epoch + 1) % save_interval == 0

            # Save always requires eval first
            if should_save and not should_eval:
                should_eval = True

            if should_eval:
                val_loss = self.validate()
                self.val_losses.append(val_loss)

                if self.use_wandb:
                    wandb.log({"epoch": epoch + 1, "val/loss": val_loss}, step=num_updates)

                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    patience_counter = 0
                    if save_best:
                        self.best_model_state = copy.deepcopy(self.model.state_dict())
                        best_model_dirty = True
                else:
                    patience_counter += 1

                if patience_counter >= self.patience:
                    # Flush best model before early stopping
                    if best_model_dirty:
                        self._save_best_ckpt(epoch + 1, output_dir)
                        best_model_dirty = False
                    logger.info("Early stopping at epoch %d", epoch + 1)
                    break

            # --- Save checkpoint (must have eval'd) ---
            if should_save:
                if best_model_dirty:
                    self._save_best_ckpt(epoch + 1, output_dir)
                    best_model_dirty = False

                n_save_samples = int(exporter_cfg.get("n_save_samples", 0))
                if n_save_samples > 0:
                    sample_to_h5(
                        self.model, self.cfg, n_save_samples,
                        output_path=output_dir / f"samples_epoch_{epoch + 1}.h5",
                        device=self.device,
                    )

                keep_last_n = int(exporter_cfg.get("keep_last_n_checkpoints", 1))
                if keep_last_n != 0:
                    ckpt_path = output_dir / f"checkpoint_epoch_{epoch + 1}"
                    ckpt_path.mkdir(parents=True, exist_ok=True)
                    torch.save({
                        "epoch": epoch + 1,
                        "model_state_dict": copy.deepcopy(self.model.state_dict()),
                        "optimizer_state_dict": self.optimizer.state_dict(),
                        "best_val_loss": self.best_val_loss,
                    }, ckpt_path / "model.pth")

                    if keep_last_n > 0:
                        checkpoints = sorted(output_dir.glob("checkpoint_epoch_*"))
                        if len(checkpoints) > keep_last_n:
                            for old_ckpt in checkpoints[:-keep_last_n]:
                                if old_ckpt.is_dir():
                                    shutil.rmtree(old_ckpt)

            pbar.set_postfix({
                "train_loss": f"{avg_train_loss:.6f}",
                "val_loss": f"{val_loss:.6f}" if val_loss is not None else "n/a",
                "best_val": f"{self.best_val_loss:.6f}",
                "beta": f"{beta:.4f}",
            })

        pbar.close()

        # Final flush
        if best_model_dirty:
            self._save_best_ckpt(self.epochs, output_dir)
            best_model_dirty = False

        if self.use_wandb:
            wandb.run.summary["best_val_loss"] = self.best_val_loss
            wandb.finish()

        return {
            "best_val_loss": self.best_val_loss,
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "total_updates": num_updates,
        }
