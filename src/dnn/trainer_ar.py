import copy
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import wandb
from accelerate import Accelerator
from omegaconf import DictConfig
from torch.utils.data import DataLoader
from tqdm import trange

from src.dnn.utils import (
    EMA,
    WarmupCosineScheduler,
    max_abs_l1_error,
    max_rel_l1_error,
    mean_abs_l1_error,
    mean_rel_l1_error,
    mean_l2_error,
    root_mean_l2_error,
    r2_score,
    pearson_corr,
    cosine_similarity,
    peak_x_abs_error,
    peak_x_rel_error,
    peak_y_abs_error,
    peak_y_rel_error,
)

logger = logging.getLogger(__name__)

from src.co4icf.pipeline.schema import GLOBAL_SCALE

_ROLLOUT_LEN = 160

EV_TO_ERG = 1.602176634e-12
AMU_TO_G = 1.66053906660e-24
MION_G = 2.5 * AMU_TO_G


class TrainerAR:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        omega_args: DictConfig,
        init_ckpt: Optional[str] = None,
    ):
        self.config: DictConfig = omega_args
        self.optim_cfg: DictConfig = omega_args.optim

        self.max_grad_norm = self.optim_cfg.get("max_grad_norm", 1.0)
        self.grad_accumulation_steps = self.optim_cfg.get("grad_accumulation_steps", 1)

        self.accelerator = Accelerator(
            gradient_accumulation_steps=self.grad_accumulation_steps,
            mixed_precision="fp16" if torch.cuda.is_available() else "no",
            log_with="wandb"
            if omega_args.get("logging", {}).get("backend") == "wandb"
            else None,
        )

        learning_rate: float = self.optim_cfg.get("learning_rate", 5e-4)
        weight_decay: float = 0.0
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

        self.model, self.optimizer, self.train_loader, self.val_loader, self.scheduler = (
            self.accelerator.prepare(model, optimizer, train_loader, val_loader, scheduler)
        )

        ema_cfg: DictConfig = self.optim_cfg.get("ema", {})
        self.use_ema = ema_cfg.get("use_ema", False)
        ema_decay = ema_cfg.get("ema_decay", 0.999)
        self.ema = EMA(self.accelerator.unwrap_model(self.model), decay=ema_decay) if self.use_ema else None

        tq_cfg = omega_args.get("data", {}).get("target_quantities", None)
        self.target_quantities: list[str] = list(tq_cfg) if tq_cfg is not None else ["TI_mean", "V_mean", "RHO_mean", "RHORDT"]

        logging_cfg: DictConfig = omega_args.get("logging", {})
        self.use_wandb: bool = logging_cfg.get("backend") == "wandb"
        self.wandb_config: DictConfig = {}
        if self.use_wandb:
            wandb_cfg: DictConfig = logging_cfg.get("wandb", {})
            self.wandb_config = {
                "project": wandb_cfg.get("project", "ICF_ML"),
                "name": wandb_cfg.get(
                    "wandb_run_name", f"train_ar_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                ),
                "mode": wandb_cfg.get("mode", "offline"),
                "notes": wandb_cfg.get("notes", ""),
                "resume_id": wandb_cfg.get("resume_id", None),
            }

        self.train_losses: list[float] = []
        self.val_losses: list[float] = []
        self.learning_rates: list[float] = []
        self.best_val_loss: float = float("inf")
        self.best_model_state = None

        self._init_weights(init_ckpt)

        loss_lambdas = self.optim_cfg.get("loss_lambdas", {})
        self.lambda_m = float(loss_lambdas.get("loss_m", 0.0))
        self.lambda_p = float(loss_lambdas.get("loss_p", 0.0))
        self.lambda_E = float(loss_lambdas.get("loss_E", 0.0))
        self.use_physics = (self.lambda_m > 0 or self.lambda_p > 0 or self.lambda_E > 0)

        self._qty_index: Dict[str, int] = {q: i for i, q in enumerate(self.target_quantities)}
        self._lambda_stop = float(self.optim_cfg.loss_lambdas.get("loss_stop", 1.0))

        self.accelerator.print(f"TrainerAR initialized on device: {self.accelerator.device}")
        self.accelerator.print(f"EMA: {self.use_ema}, WandB: {self.use_wandb}")
        if self.use_physics:
            self.accelerator.print(
                f"Physics loss: lambda_m={self.lambda_m}, lambda_p={self.lambda_p}, lambda_E={self.lambda_E}"
            )

    def _init_weights(self, init_ckpt: Optional[str] = None):
        if init_ckpt is None:
            return

        ckpt_path = Path(str(init_ckpt))
        if not ckpt_path.exists():
            raise FileNotFoundError(f"init_ckpt not found: {ckpt_path}")

        if ckpt_path.is_dir():
            ckpt_file = ckpt_path / "best_model.pth"
        else:
            ckpt_file = ckpt_path

        if not ckpt_file.exists():
            raise FileNotFoundError(f"Checkpoint file not found: {ckpt_file}")

        obj = torch.load(str(ckpt_file), map_location=self.accelerator.device)
        if isinstance(obj, dict) and "model_state_dict" in obj:
            state_dict = obj["model_state_dict"]
        elif isinstance(obj, dict):
            state_dict = obj
        else:
            raise ValueError(f"Unrecognized checkpoint format: {ckpt_file}")

        unwrapped_model = self.accelerator.unwrap_model(self.model)
        unwrapped_model.load_state_dict(state_dict, strict=True)

    def _build_context(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        laser = batch["laser_waveform"]
        target = batch["target_params"]
        if laser.dim() != 2:
            laser = laser.view(laser.shape[0], -1)
        if target.dim() != 2:
            target = target.view(target.shape[0], -1)
        return torch.cat([laser, target], dim=1)

    def _build_teacher_forcing_inputs(self, y_true: torch.Tensor) -> torch.Tensor:
        if y_true.dim() != 3:
            raise ValueError(f"y_true must be (B, T, D), got {tuple(y_true.shape)}")
        b, t, d = y_true.shape
        y_in = torch.zeros((b, t, d), device=y_true.device, dtype=y_true.dtype)
        if t > 1:
            y_in[:, 1:, :] = y_true[:, :-1, :]
        return y_in

    @staticmethod
    def _m_grad_norm(laser_waveform: torch.Tensor, output_scalers: dict) -> torch.Tensor:
        safe_laser = (torch.relu(laser_waveform) + 1e-6) * float(output_scalers.get("LPOWER", 1.0))
        term1 = 1.3e6
        term2 = (1.0 / 2.0) ** (2.0 / 3.0)
        term3 = (0.35 / safe_laser) ** (4.0 / 3.0)
        term4 = (1.0e15 / safe_laser) ** (1.0 / 3.0)
        return term1 * term2 * term3 * term4

    @staticmethod
    def _calculate_mass(layer_mass: torch.Tensor, boundary_index: torch.Tensor) -> torch.Tensor:
        B, num_layers = layer_mass.shape
        cumsum_mass = torch.cumsum(layer_mass, dim=1)
        zeros = torch.zeros((B, 1), device=layer_mass.device, dtype=layer_mass.dtype)
        padded_cumsum = torch.cat([zeros, cumsum_mass], dim=1)
        idx = boundary_index.clamp(0, num_layers)
        idx_floor = idx.floor().long()
        idx_ceil = (idx_floor + 1).clamp(max=num_layers)
        weight = idx - idx_floor.float()
        mass_floor = torch.gather(padded_cumsum, 1, idx_floor)
        mass_ceil = torch.gather(padded_cumsum, 1, idx_ceil)
        return mass_floor * (1.0 - weight) + mass_ceil * weight

    def _compute_physics_loss(
        self,
        y_pred: torch.Tensor,
        batch: Dict[str, torch.Tensor],
        mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        dev = y_pred.device
        zero = torch.tensor(0.0, device=dev, dtype=torch.float32)
        result: Dict[str, torch.Tensor] = {"loss_m": zero, "loss_p": zero, "loss_E": zero}

        if "ablation_boundary" not in self._qty_index:
            return result
        vel_key = None
        for k in ("new_ablation_mass_avg_velocity", "ablation_mass_avg_velocity"):
            if k in self._qty_index:
                vel_key = k
                break
        if vel_key is None:
            return result
        if "layer_mass" not in batch or "boundary_ion_temperature" not in batch:
            return result
        if "ablation_boundary_radius" not in batch:
            return result

        phys_dtype = torch.float32
        B, T, D = y_pred.shape

        idx_boundary = self._qty_index["ablation_boundary"]
        idx_velocity = self._qty_index[vel_key]

        s_boundary = float(GLOBAL_SCALE.get("ablation_boundary", 1.0) or 1.0)
        s_velocity = float(GLOBAL_SCALE.get(vel_key, 1.0) or 1.0)

        pred_boundary = (y_pred[:, :, idx_boundary].float() * s_boundary).to(phys_dtype)
        pred_velocity = (y_pred[:, :, idx_velocity].float() * s_velocity).to(phys_dtype)

        gt_radius = batch["ablation_boundary_radius"].to(dtype=phys_dtype)
        gt_bion_temp = batch["boundary_ion_temperature"].to(dtype=phys_dtype)
        layer_mass = batch["layer_mass"].to(dtype=phys_dtype)
        laser_wf_full = batch["laser_waveform"].to(dtype=phys_dtype)

        if "window_start" in batch:
            ws = batch["window_start"]
            laser_wf_list = []
            for bi in range(B):
                s = int(ws[bi].item())
                lw_i = laser_wf_full[bi]
                sliced = lw_i[s : s + T]
                if sliced.shape[0] < T:
                    sliced = F.pad(sliced, (0, T - sliced.shape[0]))
                laser_wf_list.append(sliced)
            laser_wf = torch.stack(laser_wf_list, dim=0)
        else:
            laser_wf = laser_wf_full[:, :T]

        dotm_A = self._m_grad_norm(laser_wf, GLOBAL_SCALE)
        dotM_abl = dotm_A * 4 * torch.pi * (gt_radius ** 2)
        dt = 0.05e-9

        mass = self._calculate_mass(layer_mass, pred_boundary)

        mass_target_curve = torch.cumsum(dotM_abl, dim=1) * dt
        mass_init = layer_mass.sum(dim=1, keepdim=True)
        mass_limit = torch.clamp(mass_init - mass_target_curve, min=0.0)

        m = mask.to(dtype=phys_dtype)

        if self.lambda_m > 0:
            mass_violation = torch.relu(mass - mass_limit)
            result["loss_m"] = (((mass_violation ** 2) * m).sum() / m.sum().clamp(min=1.0)).float()

        u_ex = 2 * torch.sqrt(torch.clamp(gt_bion_temp, min=0.0) * EV_TO_ERG / MION_G)

        if self.lambda_p > 0:
            p = -mass * pred_velocity
            p_confine = torch.cumsum(dotM_abl * u_ex, dim=1) * dt
            p_violation = torch.relu(p - p_confine)
            result["loss_p"] = (((p_violation ** 2) * m).sum() / m.sum().clamp(min=1.0)).float()

        if self.lambda_E > 0:
            eps = torch.tensor(1e-12, device=dev, dtype=phys_dtype)
            u_imp = torch.cumsum(u_ex * dotM_abl / (mass_limit + eps), dim=1) * dt
            energy = 0.5 * mass * (pred_velocity ** 2)
            energy_limit = 0.5 * mass_limit * (u_imp ** 2)
            energy_violation = torch.relu(energy - energy_limit)
            result["loss_E"] = (((energy_violation ** 2) * m).sum() / m.sum().clamp(min=1.0)).float()

        return result

    @staticmethod
    def _masked_mse(y_pred: torch.Tensor, y_true: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        err = (y_pred - y_true).pow(2).mean(dim=-1)
        m = mask.to(dtype=err.dtype)
        denom = torch.clamp(m.sum(), min=1.0)
        return (err * m).sum() / denom

    @staticmethod
    def _masked_bce_with_logits(
        logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        m = mask.to(dtype=bce.dtype)
        denom = torch.clamp(m.sum(), min=1.0)
        return (bce * m).sum() / denom

    def validate(self, use_ema: bool = True) -> Dict[str, float]:
        self.model.eval()

        if self.ema is not None and use_ema:
            self.ema.apply_shadow()

        loss_acc = torch.tensor(0.0, device=self.accelerator.device)
        loss_y_acc = torch.tensor(0.0, device=self.accelerator.device)
        loss_stop_acc = torch.tensor(0.0, device=self.accelerator.device)
        loss_m_acc = torch.tensor(0.0, device=self.accelerator.device)
        loss_p_acc = torch.tensor(0.0, device=self.accelerator.device)
        loss_E_acc = torch.tensor(0.0, device=self.accelerator.device)
        n_batches = 0
        num_samples = 0

        stop_correct = torch.tensor(0, dtype=torch.long, device=self.accelerator.device)
        stop_count = 0

        qn = len(self.target_quantities)
        r2_acc = torch.zeros(qn, device=self.accelerator.device)
        l2_acc = torch.zeros(qn, device=self.accelerator.device)
        l1_acc = torch.zeros(qn, device=self.accelerator.device)

        with torch.no_grad():
            for batch in self.val_loader:
                if not isinstance(batch, dict):
                    raise ValueError("TrainerAR expects dict batches")

                context = self._build_context(batch)
                y_true = batch["y_seq"]
                y_mask = batch["y_mask"].bool()
                stop_targets = batch["stop_targets"]

                y_in = self._build_teacher_forcing_inputs(y_true)
                y_pred, stop_logits = self.model(context=context, y_in=y_in, y_mask=y_mask)

                loss_y = self._masked_mse(y_pred, y_true, y_mask)
                loss_stop = self._masked_bce_with_logits(stop_logits, stop_targets, y_mask)

                loss = loss_y + self._lambda_stop * loss_stop

                if self.use_physics:
                    phys = self._compute_physics_loss(y_pred, batch, y_mask)
                    loss = loss + self.lambda_m * phys["loss_m"] + self.lambda_p * phys["loss_p"] + self.lambda_E * phys["loss_E"]
                    loss_m_acc += phys["loss_m"].detach()
                    loss_p_acc += phys["loss_p"].detach()
                    loss_E_acc += phys["loss_E"].detach()

                loss_acc += loss.detach()
                loss_y_acc += loss_y.detach()
                loss_stop_acc += loss_stop.detach()
                n_batches += 1

                pred_stop_idx = torch.argmax(stop_logits.masked_fill(~y_mask, float("-inf")), dim=1)
                true_stop_idx = torch.argmax(stop_targets.masked_fill(~y_mask, 0.0), dim=1)
                stop_correct += (pred_stop_idx == true_stop_idx).sum()
                stop_count += pred_stop_idx.numel()

                b, t, d = y_pred.shape
                if d == qn and t > 0:
                    num_samples += b
                    mask_f = y_mask.float().unsqueeze(-1)
                    n_valid = mask_f.sum(dim=1).clamp(min=1.0)

                    diff = (y_pred - y_true) * mask_f
                    l2_per = (diff ** 2).sum(dim=1) / n_valid
                    l1_per = diff.abs().sum(dim=1) / n_valid

                    mean_gt = (y_true * mask_f).sum(dim=1, keepdim=True) / n_valid.unsqueeze(1)
                    ss_res = ((y_true - y_pred) * mask_f).pow(2).sum(dim=1)
                    ss_tot = ((y_true - mean_gt) * mask_f).pow(2).sum(dim=1).clamp(min=1e-8)
                    r2_per = 1.0 - ss_res / ss_tot

                    r2_acc += r2_per.sum(dim=0)
                    l2_acc += l2_per.sum(dim=0)
                    l1_acc += l1_per.sum(dim=0)

        if self.ema is not None and use_ema:
            self.ema.restore()

        denom = float(max(1, n_batches))
        out: Dict[str, float] = {
            "val/loss": float(loss_acc.item()) / denom,
            "val/loss_y": float(loss_y_acc.item()) / denom,
            "val/loss_stop": float(loss_stop_acc.item()) / denom,
        }
        if self.use_physics:
            out["val/loss_m"] = float(loss_m_acc.item()) / denom
            out["val/loss_p"] = float(loss_p_acc.item()) / denom
            out["val/loss_E"] = float(loss_E_acc.item()) / denom
            out["val/loss_l2"] = float(loss_y_acc.item()) / denom
        if stop_count > 0:
            out["val/stop_idx_acc"] = float(stop_correct.item()) / stop_count

        if num_samples > 0:
            for qi in range(qn):
                out[f"val/q{qi}/r2"] = float(r2_acc[qi].item()) / num_samples
                out[f"val/q{qi}/mean_l2_error"] = float(l2_acc[qi].item()) / num_samples
                out[f"val/q{qi}/mean_abs_l1_error"] = float(l1_acc[qi].item()) / num_samples
            out["val/all/r2"] = float(r2_acc.sum().item()) / (num_samples * qn)
            out["val/all/mean_l2_error"] = float(l2_acc.sum().item()) / (num_samples * qn)
            out["val/all/mean_abs_l1_error"] = float(l1_acc.sum().item()) / (num_samples * qn)

        return out

    def train(self) -> Dict[str, object]:
        exporter_cfg: DictConfig = self.config.get("exporter", {})
        save_interval: int = exporter_cfg.get("save_per_updates", 100)
        save_best: bool = exporter_cfg.get("save_best", True)

        epochs = int(self.optim_cfg.get("epochs", 2000))
        patience = int(self.optim_cfg.get("patience", 200))

        output_dir = Path(exporter_cfg.get("out_dir", "ckpts/ar/debug"))
        output_dir.mkdir(parents=True, exist_ok=True)

        if self.use_wandb:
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
        last_val_loss: Optional[float] = None
        last_train_update_loss: Optional[float] = None

        pbar = trange(epochs, desc="TrainAR", unit="epoch")
        for epoch in pbar:
            actual_epochs = epoch + 1
            current_lr = float(self.optimizer.param_groups[0]["lr"])
            self.learning_rates.append(current_lr)

            self.model.train()
            total_epoch_loss = 0.0
            num_epoch_updates = 0
            step_loss_acc = torch.tensor(0.0, device=self.accelerator.device)
            step_loss_y_acc = torch.tensor(0.0, device=self.accelerator.device)
            step_loss_stop_acc = torch.tensor(0.0, device=self.accelerator.device)
            step_loss_count = 0
            step_loss_m_acc = torch.tensor(0.0, device=self.accelerator.device)
            step_loss_p_acc = torch.tensor(0.0, device=self.accelerator.device)
            step_loss_E_acc = torch.tensor(0.0, device=self.accelerator.device)
            early_stop = False

            for batch in self.train_loader:
                if not isinstance(batch, dict):
                    raise ValueError("TrainerAR expects dict batches")

                context = self._build_context(batch)
                y_true = batch["y_seq"]
                y_mask = batch["y_mask"].bool()
                stop_targets = batch["stop_targets"]

                y_in = self._build_teacher_forcing_inputs(y_true)

                with self.accelerator.accumulate(self.model):
                    y_pred, stop_logits = self.model(context=context, y_in=y_in, y_mask=y_mask)

                    loss_y = self._masked_mse(y_pred, y_true, y_mask)
                    loss_stop = self._masked_bce_with_logits(stop_logits, stop_targets, y_mask)

                    loss = loss_y + self._lambda_stop * loss_stop

                    if self.use_physics:
                        phys = self._compute_physics_loss(y_pred, batch, y_mask)
                        loss = loss + self.lambda_m * phys["loss_m"] + self.lambda_p * phys["loss_p"] + self.lambda_E * phys["loss_E"]
                        step_loss_m_acc += phys["loss_m"].detach()
                        step_loss_p_acc += phys["loss_p"].detach()
                        step_loss_E_acc += phys["loss_E"].detach()

                    self.accelerator.backward(loss)

                    step_loss_acc += loss.detach()
                    step_loss_y_acc += loss_y.detach()
                    step_loss_stop_acc += loss_stop.detach()
                    step_loss_count += 1

                    if self.accelerator.sync_gradients:
                        self.accelerator.clip_grad_norm_(
                            self.model.parameters(), float(self.max_grad_norm)
                        )
                        self.optimizer.step()
                        self.optimizer.zero_grad()

                        if self.ema is not None:
                            self.ema.update()

                        num_updates += 1
                        num_epoch_updates += 1

                        should_validate = save_interval and num_updates % int(save_interval) == 0
                        should_log = self.use_wandb and (num_updates % 10 == 0 or should_validate)

                        if should_log or should_validate:
                            denom = max(1, step_loss_count)
                            update_loss = float(step_loss_acc.item()) / denom
                            last_train_update_loss = update_loss
                            total_epoch_loss += update_loss * denom

                            if should_log and self.use_wandb:
                                wandb_log_dict = {
                                    "epoch": epoch + 1,
                                    "update": num_updates,
                                    "lr": current_lr,
                                    "train/loss": update_loss,
                                    "train/loss_y": float(step_loss_y_acc.item()) / denom,
                                    "train/loss_stop": float(step_loss_stop_acc.item()) / denom,
                                }
                                if self.use_physics:
                                    wandb_log_dict["train/loss_m"] = float(step_loss_m_acc.item()) / denom
                                    wandb_log_dict["train/loss_p"] = float(step_loss_p_acc.item()) / denom
                                    wandb_log_dict["train/loss_E"] = float(step_loss_E_acc.item()) / denom
                                wandb.log(wandb_log_dict, step=num_updates)

                        step_loss_acc.zero_()
                        step_loss_y_acc.zero_()
                        step_loss_stop_acc.zero_()
                        step_loss_count = 0
                        step_loss_m_acc.zero_()
                        step_loss_p_acc.zero_()
                        step_loss_E_acc.zero_()

                        if save_interval and num_updates % int(save_interval) == 0:
                            val_metrics = self.validate(use_ema=self.use_ema)
                            val_loss = float(val_metrics.get("val/loss", float("inf")))
                            last_val_loss = val_loss
                            self.val_losses.append(val_loss)

                            if self.use_wandb:
                                log_dict = dict(val_metrics)
                                log_dict.update(
                                    {
                                        "epoch": epoch + 1,
                                        "update": num_updates,
                                        "loss_ratio": val_loss / update_loss if update_loss > 0 else 0.0,
                                    }
                                )
                                wandb.log(log_dict, step=num_updates)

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

                                    model_path = output_dir / "best_model.pth"
                                    checkpoint = {
                                        "epoch": epoch + 1,
                                        "update": num_updates,
                                        "model_state_dict": self.best_model_state,
                                        "best_val_loss": self.best_val_loss,
                                    }
                                    if self.ema is not None:
                                        checkpoint["ema_state_dict"] = self.ema.shadow
                                    torch.save(checkpoint, model_path)
                                    self.accelerator.print(f"Best model saved to {model_path}")
                            else:
                                patience_counter += 1

                            if patience_counter >= patience:
                                self.accelerator.print(
                                    f"Early stopping at epoch {epoch+1}, update {num_updates}"
                                )
                                early_stop = True

                if early_stop:
                    break

            train_loss = (total_epoch_loss / num_epoch_updates) if num_epoch_updates > 0 else 0.0
            self.train_losses.append(float(train_loss))

            self.accelerator.wait_for_everyone()
            pbar.set_postfix(
                {
                    "train_loss": f"{train_loss:.6f}",
                    "val_loss": f"{last_val_loss:.6f}" if last_val_loss is not None else "n/a",
                    "best_val": f"{self.best_val_loss:.6f}",
                    "lr": f"{current_lr:.2e}",
                    "patience": f"{patience_counter}/{patience}",
                    "update_loss": f"{last_train_update_loss:.6f}"
                    if last_train_update_loss is not None
                    else "n/a",
                    "updates": f"{num_updates}",
                }
            )

            self.scheduler.step()

            if early_stop:
                break

        pbar.close()

        if self.use_wandb and self.accelerator.is_main_process:
            wandb.run.summary["best_val_loss"] = self.best_val_loss
            wandb.finish()

        self.accelerator.print(f"Training completed! Best val loss: {self.best_val_loss:.6f}")
        return {
            "best_val_loss": self.best_val_loss,
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "learning_rates": self.learning_rates,
            "total_updates": num_updates,
            "actual_epochs": actual_epochs,
        }
