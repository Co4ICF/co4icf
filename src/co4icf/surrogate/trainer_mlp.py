import copy
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import matplotlib
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import wandb
from accelerate import Accelerator
from omegaconf import DictConfig
from torch.utils.data import DataLoader
from tqdm import trange

from src.co4icf.pipeline.schema import GLOBAL_SCALE
from src.co4icf.surrogate.train_utils import exists, has_method
from src.co4icf.surrogate.utils import (
    EMA,
    WarmupCosineScheduler,
    _to_2d_float,
    cosine_similarity,
    max_abs_l1_error,
    max_rel_l1_error,
    mean_abs_l1_error,
    mean_l2_error,
    mean_rel_l1_error,
    peak_x_abs_error,
    peak_x_rel_error,
    peak_y_abs_error,
    peak_y_rel_error,
    pearson_corr,
    r2_score,
    root_mean_l2_error,
)

matplotlib.use("Agg")
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "SimHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

logger = logging.getLogger(__name__)

_VAL_SEQ_LEN = 160


class MLPTrainer:
    """Non-autoregressive surrogate trainer."""

    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        omega_args: DictConfig,
        init_ckpt: Optional[str] = None,
    ):
        self.config: DictConfig = omega_args
        self.optim_cfg: DictConfig = omega_args.optim
        self.max_grad_norm = self.optim_cfg.get("max_grad_norm", 1.0)
        self.grad_accumulation_steps = self.optim_cfg.get("grad_accumulation_steps", 1)
        self.loss_anomaly_threshold = float(self.optim_cfg.get("loss_anomaly_threshold", 1e6))

        self.accelerator = Accelerator(
            gradient_accumulation_steps=self.grad_accumulation_steps,
            mixed_precision="fp16" if torch.cuda.is_available() else "no",
            log_with="wandb" if omega_args.get("logging", {}).get("backend") == "wandb" else None,
        )

        self.criterion = criterion
        match self.criterion.__class__.__name__:
            case "MSELossWithPhysics":
                logger.warning("USE PHYSICAL LOSS")
            case "MSELoss":
                logger.warning("Vanilla L2Loss")
            case _:
                raise ValueError("Loss not allowed")

        learning_rate = float(self.optim_cfg.get("learning_rate", 5e-4))
        weight_decay = 0.0
        if self.optim_cfg.loss_lambdas.get("use_l2_decay", False):
            weight_decay = self.optim_cfg.loss_lambdas.get("l2_decay_loss", 0.001)

        optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        scheduler = WarmupCosineScheduler(
            optimizer,
            warmup_epochs=self.optim_cfg.get("num_warmup_updates", 50),
            total_epochs=self.optim_cfg.get("epochs", 2000),
            min_lr=self.optim_cfg.get("start_lr", 1e-6),
            base_lr=learning_rate,
        )

        self.model, self.optimizer, self.train_loader, self.val_loader, self.scheduler = self.accelerator.prepare(
            model, optimizer, train_loader, val_loader, scheduler
        )

        ema_cfg: DictConfig = self.optim_cfg.get("ema", {})
        self.use_ema = ema_cfg.get("use_ema", True)
        ema_decay = ema_cfg.get("ema_decay", 0.999)
        self.ema = EMA(self.accelerator.unwrap_model(self.model), decay=ema_decay) if self.use_ema else None

        logging_cfg: DictConfig = omega_args.get("logging", {})
        self.use_wandb = logging_cfg.get("backend") == "wandb"
        self.use_existing_run = logging_cfg.get("use_existing_run", False)
        self.calibration_epoch_offset = logging_cfg.get("calibration_epoch_offset", 0)

        self.wandb_config: DictConfig = {}
        if self.use_wandb:
            wandb_cfg: DictConfig = logging_cfg.get("wandb", {})
            self.wandb_config = {
                "project": wandb_cfg.get("project", "ICF_ML"),
                "name": wandb_cfg.get("wandb_run_name", f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}"),
                "mode": wandb_cfg.get("mode", "offline"),
                "notes": wandb_cfg.get("notes", ""),
                "resume_id": wandb_cfg.get("resume_id"),
            }

        self.train_losses = []
        self.val_losses = []
        self.learning_rates = []
        self.best_val_loss = float("inf")
        self.best_model_state = None

        self._init_weights(init_ckpt)

    def _init_weights(self, init_ckpt: Optional[str] = None):
        if init_ckpt is None:
            return

        ckpt_path = Path(str(init_ckpt))
        if not ckpt_path.exists():
            raise FileNotFoundError(f"init_ckpt not found: {ckpt_path}")

        if ckpt_path.is_file():
            ckpt_file = ckpt_path
        else:
            best_file = ckpt_path / "best_model.pth"
            if best_file.exists():
                ckpt_file = best_file
            else:
                accel_markers = [
                    ckpt_path / "pytorch_model.bin",
                    ckpt_path / "optimizer.bin",
                    ckpt_path / "random_states_0.pkl",
                    ckpt_path / "accelerator_state.yaml",
                ]
                if any(p.exists() for p in accel_markers):
                    self.load_checkpoints(str(ckpt_path))
                    return

                ckpt_dirs = sorted(ckpt_path.glob("checkpoint_update_*"))
                if ckpt_dirs:
                    self.load_checkpoints(str(ckpt_dirs[-1]))
                    return
                raise FileNotFoundError(f"init_ckpt dir has no recognized checkpoint artifacts: {ckpt_path}")

        obj = torch.load(str(ckpt_file), map_location=self.accelerator.device)
        if isinstance(obj, dict) and "model_state_dict" in obj:
            state_dict = obj["model_state_dict"]
        elif isinstance(obj, dict) and "state_dict" in obj:
            state_dict = obj["state_dict"]
        elif isinstance(obj, dict):
            state_dict = obj
        else:
            raise ValueError(f"Unrecognized checkpoint format: {ckpt_file}")

        unwrapped_model = self.accelerator.unwrap_model(self.model)
        unwrapped_model.load_state_dict(state_dict, strict=True)
        if self.use_ema and self.ema is not None and isinstance(obj, dict) and "ema_state_dict" in obj:
            self.ema.shadow = obj["ema_state_dict"]

    def load_checkpoints(self, checkpoint_path: str):
        self.accelerator.load_state(checkpoint_path)
        if self.use_ema:
            ema_path = Path(checkpoint_path) / "ema_state.pt"
            if ema_path.exists():
                self.ema.shadow = torch.load(ema_path, map_location=self.accelerator.device)

    def save_checkpoints(self, checkpoint_path: str):
        self.accelerator.save_state(checkpoint_path)
        if self.use_ema and self.accelerator.is_main_process:
            ema_path = Path(checkpoint_path) / "ema_state.pt"
            ema_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(self.ema.shadow, ema_path)

    def validate(self, use_ema: bool = True) -> Dict[str, float]:
        self.model.eval()
        if self.ema is not None and use_ema:
            self.ema.apply_shadow()

        total_loss = 0.0
        num_batches = 0
        num_samples = 0
        num_seq_samples = 0
        sums: Dict[str, float] = {}
        phys_loss_sum_m = 0.0
        phys_loss_sum_p = 0.0
        phys_loss_sum_E = 0.0
        phys_loss_sum_l2 = 0.0

        with torch.no_grad():
            for batch in self.val_loader:
                inputs = self.parse_batch_input(batch)
                targets = self.parse_batch_target(batch)
                outputs = self.model(inputs)

                match self.criterion.__class__.__name__:
                    case "MSELossWithPhysics":
                        loss_tuple = self.criterion(outputs, batch)
                        loss = loss_tuple[0]
                        phys_loss_sum_m += float(loss_tuple[1].detach().float().item())
                        phys_loss_sum_p += float(loss_tuple[2].detach().float().item())
                        phys_loss_sum_E += float(loss_tuple[3].detach().float().item())
                        phys_loss_sum_l2 += float(loss_tuple[4].detach().float().item())
                    case "MSELoss":
                        loss = self.criterion(outputs, targets)
                    case _:
                        raise ValueError("Unsupported criterion")

                total_loss += loss.item()
                num_batches += 1

                yhat = outputs.detach()
                y = targets.detach()
                if yhat.ndim == 2 and y.ndim == 2 and yhat.shape == y.shape:
                    d = int(y.shape[1])
                    if d > 0 and d % _VAL_SEQ_LEN == 0:
                        qn = int(d // _VAL_SEQ_LEN)
                        y2 = _to_2d_float(y).reshape(y.shape[0], qn, _VAL_SEQ_LEN)
                        yhat2 = _to_2d_float(yhat).reshape(y.shape[0], qn, _VAL_SEQ_LEN)
                        batch_n = int(y.shape[0])
                        num_samples += batch_n
                        num_seq_samples += batch_n * qn

                        for qi in range(qn):
                            a = y2[:, qi, :]
                            b = yhat2[:, qi, :]
                            metrics = {
                                "max_abs_l1_error": max_abs_l1_error(a, b),
                                "max_rel_l1_error": max_rel_l1_error(a, b),
                                "mean_abs_l1_error": mean_abs_l1_error(a, b),
                                "mean_rel_l1_error": mean_rel_l1_error(a, b),
                                "mean_l2_error": mean_l2_error(a, b),
                                "root_mean_l2_error": root_mean_l2_error(a, b),
                                "r2": r2_score(a, b),
                                "pearson": pearson_corr(a, b),
                                "cosine": cosine_similarity(a, b),
                                "peak_x_abs_error": peak_x_abs_error(a, b, reverse=False),
                                "peak_x_abs_error_rev": peak_x_abs_error(a, b, reverse=True),
                                "peak_x_rel_error": peak_x_rel_error(a, b, reverse=False),
                                "peak_x_rel_error_rev": peak_x_rel_error(a, b, reverse=True),
                                "peak_y_abs_error": peak_y_abs_error(a, b, reverse=False),
                                "peak_y_abs_error_rev": peak_y_abs_error(a, b, reverse=True),
                                "peak_y_rel_error": peak_y_rel_error(a, b, reverse=False),
                                "peak_y_rel_error_rev": peak_y_rel_error(a, b, reverse=True),
                            }
                            for name, value in metrics.items():
                                q_key = f"val/q{qi}/{name}"
                                all_key = f"val/all/{name}"
                                sums[q_key] = sums.get(q_key, 0.0) + float(value.sum().item())
                                sums[all_key] = sums.get(all_key, 0.0) + float(value.sum().item())

        if self.ema is not None and use_ema:
            self.ema.restore()

        val_loss = total_loss / num_batches if num_batches > 0 else float("inf")
        out: Dict[str, float] = {"val/loss": float(val_loss)}

        if self.criterion.__class__.__name__ == "MSELossWithPhysics":
            denom = float(num_batches) if num_batches > 0 else 1.0
            out["val/loss_m"] = float(phys_loss_sum_m / denom)
            out["val/loss_p"] = float(phys_loss_sum_p / denom)
            out["val/loss_E"] = float(phys_loss_sum_E / denom)
            out["val/loss_l2"] = float(phys_loss_sum_l2 / denom)

        if num_samples > 0:
            for k, v in sums.items():
                if k.startswith("val/all/"):
                    out[k] = float(v / num_seq_samples) if num_seq_samples > 0 else float("nan")
                else:
                    out[k] = float(v / num_samples)
        return out

    def _save_best_ckpt(self, epoch: int, update: int, output_dir: Path) -> None:
        if self.best_model_state is None:
            return
        if not self.accelerator.is_main_process:
            return
        model_path = output_dir / "best_model.pth"
        checkpoint = {
            "epoch": epoch,
            "update": update,
            "model_state_dict": self.best_model_state,
            "best_val_loss": self.best_val_loss,
        }
        if self.ema is not None:
            checkpoint["ema_state_dict"] = self.ema.shadow
        torch.save(checkpoint, model_path)
        logger.info("Saved best_model.pth (val_loss=%.6f) at epoch %d update %d", self.best_val_loss, epoch, update)

    def train(self) -> Dict:
        exporter_cfg: DictConfig = self.config.get("exporter", {})
        eval_interval = int(exporter_cfg.get("eval_interval", 1))
        save_interval = int(exporter_cfg.get("save_interval", 10))
        save_best = bool(exporter_cfg.get("save_best", True))

        epochs = int(self.optim_cfg.get("epochs", 2000))
        patience = int(self.optim_cfg.get("patience", 200))

        output_dir = Path(exporter_cfg.get("out_dir", "ckpts/debug"))
        output_dir.mkdir(parents=True, exist_ok=True)

        if self.use_wandb:
            if self.use_existing_run:
                if wandb.run is None:
                    raise RuntimeError("use_existing_run=True but no active wandb.run found")
            else:
                wandb.init(
                    project=self.wandb_config.get("project", "ICF_ML"),
                    name=self.wandb_config.get("name"),
                    mode=self.wandb_config.get("mode", "offline"),
                    notes=self.wandb_config.get("notes", ""),
                    resume="allow" if self.wandb_config.get("resume_id") else None,
                    id=self.wandb_config.get("resume_id"),
                )
                wandb.config.update(
                    {
                        "epochs": epochs,
                        "batch_size": self.train_loader.batch_size,
                        "learning_rate": self.optim_cfg.get("learning_rate", 5e-4),
                        "grad_accumulation_steps": self.grad_accumulation_steps,
                        "use_ema": self.use_ema,
                    }
                )

        patience_counter = 0
        num_updates = 0
        actual_epochs = 0
        best_model_dirty = False  # True when best_model_state updated but not yet saved
        last_val_loss: Optional[float] = None
        last_train_update_loss: Optional[float] = None
        pbar = trange(epochs, desc="Train", unit="epoch")

        for epoch in pbar:
            actual_epochs = epoch + 1
            current_lr = self.optimizer.param_groups[0]["lr"]
            self.learning_rates.append(current_lr)
            self.model.train()
            total_epoch_loss = 0.0
            num_epoch_updates = 0
            step_loss_sum = 0.0
            step_loss_count = 0
            step_loss_m_sum = 0.0
            step_loss_p_sum = 0.0
            step_loss_E_sum = 0.0
            step_loss_l2_sum = 0.0
            early_stop = False

            for batch_idx, batch in enumerate(self.train_loader):
                inputs = self.parse_batch_input(batch)
                targets = self.parse_batch_target(batch)

                with self.accelerator.accumulate(self.model):
                    outputs = self.model(inputs)
                    match self.criterion.__class__.__name__:
                        case "MSELossWithPhysics":
                            loss_tuple = self.criterion(outputs, batch)
                            loss = loss_tuple[0]
                        case "MSELoss":
                            loss = self.criterion(outputs, targets)
                        case _:
                            raise ValueError("Unsupported criterion")

                    loss_value = loss.detach().float().item()
                    if loss_value != loss_value or loss_value == float("inf") or loss_value > self.loss_anomaly_threshold:
                        logger.warning(
                            "[Epoch %s Batch %s] Anomalous loss=%s, skipping update",
                            epoch + 1,
                            batch_idx,
                            f"{loss_value:.6e}",
                        )
                        self.optimizer.zero_grad()
                        continue

                    if self.criterion.__class__.__name__ == "MSELossWithPhysics":
                        step_loss_m_sum += float(loss_tuple[1].detach().float().item())
                        step_loss_p_sum += float(loss_tuple[2].detach().float().item())
                        step_loss_E_sum += float(loss_tuple[3].detach().float().item())
                        step_loss_l2_sum += float(loss_tuple[4].detach().float().item())

                    self.accelerator.backward(loss.float())
                    step_loss_sum += loss.detach().float().item()
                    step_loss_count += 1

                    if self.accelerator.sync_gradients:
                        self.accelerator.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                        self.optimizer.step()
                        self.optimizer.zero_grad()
                        if self.ema is not None:
                            self.ema.update()

                        micro_count = max(int(step_loss_count), 1)
                        update_loss = step_loss_sum / micro_count
                        last_train_update_loss = update_loss

                        update_loss_m = update_loss_p = update_loss_E = update_loss_l2 = None
                        if self.criterion.__class__.__name__ == "MSELossWithPhysics":
                            denom = float(micro_count)
                            update_loss_m = float(step_loss_m_sum / denom)
                            update_loss_p = float(step_loss_p_sum / denom)
                            update_loss_E = float(step_loss_E_sum / denom)
                            update_loss_l2 = float(step_loss_l2_sum / denom)

                        step_loss_sum = 0.0
                        step_loss_count = 0
                        step_loss_m_sum = 0.0
                        step_loss_p_sum = 0.0
                        step_loss_E_sum = 0.0
                        step_loss_l2_sum = 0.0

                        num_updates += 1
                        total_epoch_loss += update_loss
                        num_epoch_updates += 1

                        if self.use_wandb:
                            global_step = num_updates + self.calibration_epoch_offset
                            log_dict = {
                                "epoch": epoch + 1,
                                "update": num_updates,
                                "lr": current_lr,
                                "train/loss": update_loss,
                            }
                            if self.criterion.__class__.__name__ == "MSELossWithPhysics":
                                log_dict["train/loss_m"] = float(update_loss_m)
                                log_dict["train/loss_p"] = float(update_loss_p)
                                log_dict["train/loss_E"] = float(update_loss_E)
                                log_dict["train/loss_l2"] = float(update_loss_l2)
                            wandb.log(log_dict, step=global_step)

                        should_eval = eval_interval and num_updates % eval_interval == 0
                        should_save = save_interval and num_updates % save_interval == 0

                        # Save always requires eval first
                        if should_save and not should_eval:
                            should_eval = True

                        if should_eval:
                            val_metrics = self.validate(use_ema=self.use_ema)
                            val_loss = float(val_metrics.get("val/loss", float("inf")))
                            last_val_loss = val_loss
                            self.val_losses.append(val_loss)

                            if self.use_wandb:
                                global_step = num_updates + self.calibration_epoch_offset
                                log_dict = {re.sub(r"val/", "", key): value for key, value in val_metrics.items()}
                                log_dict.update(
                                    {
                                        "epoch": epoch + 1,
                                        "update": num_updates,
                                        "loss_ratio": val_loss / update_loss if update_loss > 0 else 0,
                                    }
                                )
                                wandb.log(log_dict, step=global_step)

                            if val_loss < self.best_val_loss:
                                self.best_val_loss = val_loss
                                patience_counter = 0

                                if self.accelerator.is_main_process and save_best:
                                    unwrapped_model = self.accelerator.unwrap_model(self.model)
                                    if self.ema is not None:
                                        self.ema.apply_shadow()
                                        self.best_model_state = copy.deepcopy(unwrapped_model.state_dict())
                                        self.ema.restore()
                                    else:
                                        self.best_model_state = copy.deepcopy(unwrapped_model.state_dict())
                                    best_model_dirty = True
                            else:
                                patience_counter += 1

                            if patience_counter >= patience:
                                # Flush best model before early stopping
                                if best_model_dirty:
                                    self._save_best_ckpt(epoch + 1, num_updates, output_dir)
                                    best_model_dirty = False
                                early_stop = True

                        # --- Save checkpoint (must have eval'd) ---
                        if should_save:
                            if best_model_dirty:
                                self._save_best_ckpt(epoch + 1, num_updates, output_dir)
                                best_model_dirty = False

                            keep_last_n = exporter_cfg.get("keep_last_n_checkpoints", 10)
                            if keep_last_n != 0:
                                ckpt_dir = output_dir / f"checkpoint_update_{num_updates}"
                                self.save_checkpoints(str(ckpt_dir))

                                if keep_last_n > 0 and self.accelerator.is_main_process:
                                    checkpoints = sorted(output_dir.glob("checkpoint_update_*"))
                                    if len(checkpoints) > keep_last_n:
                                        import shutil

                                        for old_ckpt in checkpoints[:-keep_last_n]:
                                            if old_ckpt.is_dir():
                                                shutil.rmtree(old_ckpt)

                if early_stop:
                    break

            train_loss = total_epoch_loss / num_epoch_updates if num_epoch_updates > 0 else 0.0
            self.train_losses.append(float(train_loss))
            self.accelerator.wait_for_everyone()
            pbar.set_postfix(
                {
                    "train_loss": f"{train_loss:.6f}",
                    "val_loss": f"{last_val_loss:.6f}" if last_val_loss is not None else "n/a",
                    "best_val": f"{self.best_val_loss:.6f}",
                    "lr": f"{current_lr:.2e}",
                    "patience": f"{patience_counter}/{patience}",
                    "update_loss": f"{last_train_update_loss:.6f}" if last_train_update_loss is not None else "n/a",
                    "updates": f"{num_updates}",
                }
            )
            self.scheduler.step()
            if early_stop:
                break

        pbar.close()

        # Final flush
        if best_model_dirty:
            self._save_best_ckpt(actual_epochs, num_updates, output_dir)
            best_model_dirty = False

        if self.use_wandb and self.accelerator.is_main_process:
            wandb.run.summary["best_val_loss"] = self.best_val_loss
            if not self.use_existing_run:
                wandb.finish()

        return {
            "best_val_loss": self.best_val_loss,
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "learning_rates": self.learning_rates,
            "total_updates": num_updates,
            "actual_epochs": actual_epochs,
        }

    def parse_batch_input(self, batch: Dict) -> torch.Tensor:
        raise NotImplementedError

    def parse_batch_target(self, batch: Dict) -> torch.Tensor:
        raise NotImplementedError


def _mlp_input(batch: Dict) -> torch.Tensor:
    return torch.cat([batch["laser_waveform"], batch["target_params"]], dim=1)


def _physics_targets(batch: Dict) -> torch.Tensor:
    targets = [
        batch["new_ablation_mass_avg_density"] / GLOBAL_SCALE["new_ablation_mass_avg_density"],
        batch["new_ablation_mass_avg_velocity"] / GLOBAL_SCALE["new_ablation_mass_avg_velocity"],
        batch["new_ablation_mass_avg_temperature"] / GLOBAL_SCALE["new_ablation_mass_avg_temperature"],
        batch["ablation_boundary"] / GLOBAL_SCALE["ablation_boundary"],
        batch["new_ablation_boundary_radius"] / GLOBAL_SCALE["new_ablation_boundary_radius"],
    ]
    return torch.cat(targets, dim=1)


class VanillaMLPTrainer(MLPTrainer):
    def parse_batch_input(self, batch: Dict) -> torch.Tensor:
        return _mlp_input(batch)

    def parse_batch_target(self, batch: Dict) -> torch.Tensor:
        if self.criterion.__class__.__name__ == "MSELoss":
            return batch["output"]
        return _physics_targets(batch)


class ResMLPTrainer(MLPTrainer):
    def parse_batch_input(self, batch: Dict) -> torch.Tensor:
        return _mlp_input(batch)

    def parse_batch_target(self, batch: Dict) -> torch.Tensor:
        if self.criterion.__class__.__name__ == "MSELoss":
            return batch["output"]
        return _physics_targets(batch)


class ConvMLPTrainer(MLPTrainer):
    def parse_batch_input(self, batch: Dict) -> torch.Tensor:
        return _mlp_input(batch)

    def parse_batch_target(self, batch: Dict) -> torch.Tensor:
        if self.criterion.__class__.__name__ == "MSELoss":
            return batch["output"]
        return _physics_targets(batch)


class AttentionMLPTrainer(MLPTrainer):
    def parse_batch_input(self, batch: Dict) -> torch.Tensor:
        return _mlp_input(batch)

    def parse_batch_target(self, batch: Dict) -> torch.Tensor:
        if self.criterion.__class__.__name__ == "MSELoss":
            return batch["output"]
        return _physics_targets(batch)
