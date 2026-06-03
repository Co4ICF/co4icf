import os
import re
import copy
import logging

from datetime import datetime
from typing import Dict, Optional, Tuple, List
from tqdm import trange

import torch
import torch.nn as nn
import torch.optim as optim
import wandb

from torch.utils.data import DataLoader
from omegaconf import DictConfig
from accelerate import Accelerator

import matplotlib
import matplotlib.pyplot as plt
matplotlib.use('Agg')
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'SimHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

from src.dnn.utils import (
    EMA,
    WarmupCosineScheduler,
    _to_2d_float,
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

from src.dnn.train_utils import exists, has_method

logger = logging.getLogger(__name__)

from src.co4icf.pipeline.schema import GLOBAL_SCALE

_VAL_SEQ_LEN = 160
_EPS = 1e-8

class MLPTrainer:
    """非时序代理模型训练器"""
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
        self.max_grad_norm = self.optim_cfg.get('max_grad_norm', 1.0)
        self.grad_accumulation_steps = self.optim_cfg.get('grad_accumulation_steps', 1)
        self.loss_anomaly_threshold = float(self.optim_cfg.get('loss_anomaly_threshold', 1e6))
        
        self.accelerator = Accelerator(
            gradient_accumulation_steps=self.grad_accumulation_steps,
            mixed_precision='fp16' if torch.cuda.is_available() else 'no',  # 自动管理混合精度
            log_with= 'wandb' \
                if omega_args.get('logging', {}).get('backend') == 'wandb' \
                else None,
        )
        
        self.criterion: nn.Module = criterion
        match self.criterion.__class__.__name__:
            case "MSELossWithPhysics":
                logger.warning("USE PHYSICAL LOSS")
            case "MSELoss":
                logger.warning("Vanilla L2Loss")
            case _:
                logger.error("ERROR: Loss not allowed")
                import sys; sys.exit(-1)
        
        learning_rate: float = self.optim_cfg.get('learning_rate', 5e-4)
        weight_decay: float = 0.0
        if self.optim_cfg.loss_lambdas.get('use_l2_decay', False):
            weight_decay = self.optim_cfg.loss_lambdas.get('l2_decay_loss', 0.001)
        
        optimizer = optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        scheduler = WarmupCosineScheduler(
            optimizer,
            warmup_epochs=self.optim_cfg.get('num_warmup_updates', 50),
            total_epochs=self.optim_cfg.get('epochs', 2000),
            min_lr=self.optim_cfg.get('start_lr', 1e-6),
            base_lr=learning_rate,
        )
        
        self.model, self.optimizer, self.train_loader, self.val_loader, self.scheduler = \
            self.accelerator.prepare(model, optimizer, train_loader, val_loader, scheduler)

        # EMA 配置（在 prepare 之后）
        ema_cfg: DictConfig = self.optim_cfg.get('ema', {})
        self.use_ema = ema_cfg.get('use_ema', True)
        ema_decay = ema_cfg.get('ema_decay', 0.999)
        self.ema = EMA(self.accelerator.unwrap_model(self.model), decay=ema_decay) if self.use_ema else None
        
        # WandB 配置
        logging_cfg: DictConfig = omega_args.get('logging', {})
        self.use_wandb: bool = logging_cfg.get('backend') == 'wandb'
        # zjt 改装
        self.use_existing_run: bool = logging_cfg.get('use_existing_run', False)
        self.calibration_epoch_offset: int = logging_cfg.get('calibration_epoch_offset', 0)
        self.metric_prefix: str = logging_cfg.get('metric_prefix', '')

        if self.use_wandb and self.metric_prefix:
            logger.warning(f"[Trainer] Received calibration_epoch_offset={self.calibration_epoch_offset}, metric_prefix={self.metric_prefix}")
        
        self.wandb_config: DictConfig = {}
        if self.use_wandb:
            wandb_cfg: DictConfig = logging_cfg.get('wandb', {})
            self.wandb_config = {
                'project':  wandb_cfg.get('project', 'ICF_ML'),
                'name':     wandb_cfg.get('wandb_run_name', f'train_{datetime.now().strftime("%Y%m%d_%H%M%S")}'),
                'mode':     wandb_cfg.get('mode', 'offline'),
                'notes':    wandb_cfg.get('notes', ''),
                'resume_id': wandb_cfg.get('resume_id', None),
            }
        
        # 训练历史
        self.train_losses = []
        self.val_losses = []
        self.learning_rates = []
        self.best_val_loss = float('inf')
        self.best_model_state = None

        self._init_weights(init_ckpt)
        
        self.accelerator.print(f"Trainer initialized on device: {self.accelerator.device}")
        self.accelerator.print(f"Mixed Precision: {self.accelerator.mixed_precision}, Distributed: {self.accelerator.distributed_type}")
        self.accelerator.print(f"EMA: {self.use_ema}, WandB: {self.use_wandb}")
        self.accelerator.print(f"Learning rate: {learning_rate}, Weight decay: {weight_decay}")
        self.accelerator.print(f"Max grad norm: {self.max_grad_norm}, Grad accumulation: {self.grad_accumulation_steps}")
    
    def _init_weights(self, init_ckpt: Optional[str] = None):
        """加载初始权重（由 train_mlp.py 判断是否需要传入 init_ckpt）。"""
        if init_ckpt is None:
            return

        ckpt_path = Path(str(init_ckpt))
        if not ckpt_path.exists():
            raise FileNotFoundError(f"init_ckpt not found: {ckpt_path}")

        # 1) 文件：一般是 best_model.pth
        if ckpt_path.is_file():
            ckpt_file = ckpt_path
        else:
            # 2) 目录：优先找 best_model.pth
            best_file = ckpt_path / 'best_model.pth'
            if best_file.exists():
                ckpt_file = best_file
            else:
                # 3) 目录：如果是 accelerate.save_state 的产物，就直接 load_state
                accel_markers = [
                    ckpt_path / 'pytorch_model.bin',
                    ckpt_path / 'optimizer.bin',
                    ckpt_path / 'random_states_0.pkl',
                    ckpt_path / 'accelerator_state.yaml',
                ]
                if any(p.exists() for p in accel_markers):
                    self.load_checkpoints(str(ckpt_path))
                    return

                # 4) 目录：如果是 run 目录，尝试加载最新 checkpoint_update_*
                ckpt_dirs = sorted(ckpt_path.glob('checkpoint_update_*'))
                if len(ckpt_dirs) > 0:
                    self.load_checkpoints(str(ckpt_dirs[-1]))
                    return

                raise FileNotFoundError(
                    f"init_ckpt dir has no recognized checkpoint artifacts: {ckpt_path}"
                )

        obj = torch.load(str(ckpt_file), map_location=self.accelerator.device)
        if isinstance(obj, dict) and 'model_state_dict' in obj:
            state_dict = obj['model_state_dict']
        elif isinstance(obj, dict) and 'state_dict' in obj:
            state_dict = obj['state_dict']
        elif isinstance(obj, dict):
            state_dict = obj
        else:
            raise ValueError(f"Unrecognized checkpoint format: {ckpt_file}")

        unwrapped_model = self.accelerator.unwrap_model(self.model)
        unwrapped_model.load_state_dict(state_dict, strict=True)

        if self.use_ema and self.ema is not None and isinstance(obj, dict) and 'ema_state_dict' in obj:
            self.ema.shadow = obj['ema_state_dict']

    
    def load_checkpoints(self, checkpoint_path: str):
        self.accelerator.load_state(checkpoint_path)
        
        # 加载 EMA 和其他自定义状态
        if self.use_ema:
            ema_path = Path(checkpoint_path) / 'ema_state.pt'
            if ema_path.exists():
                self.ema.shadow = torch.load(ema_path, map_location=self.accelerator.device)
    
    def save_checkpoints(self, checkpoint_path: str):
        self.accelerator.save_state(checkpoint_path)
        
        # 保存 EMA（仅在主进程）
        if self.use_ema and self.accelerator.is_main_process:
            ema_path = Path(checkpoint_path) / 'ema_state.pt'
            ema_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(self.ema.shadow, ema_path)
    
    def validate(self, use_ema: bool = True) -> Dict[str, float]:
        """
        验证模型
        
        Parameters:
        -----------
        use_ema : bool
            是否使用EMA权重
            
        Returns:
        --------
        Dict[str, float]
            各种参数，需要让 wandb 记录
        """
        self.model.eval()
        
        # 应用EMA权重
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
                # TODO: 由于 val_loader 需要使用 Datasets, 
                # 这里是喂给模型的数据接口，在这里，需要等 zjt 完成采样以后重写
                if isinstance(batch, dict):
                    inputs = self.parse_batch_input(batch)
                    targets = self.parse_batch_target(batch)
                else:
                    inputs, targets = batch
                
                outputs = self.model(inputs)
                loss = None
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
                
                total_loss += loss.item()
                num_batches += 1

                if isinstance(outputs, torch.Tensor) and isinstance(targets, torch.Tensor):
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

                                v = max_abs_l1_error(a, b)
                                sums[f'val/q{qi}/max_abs_l1_error'] = sums.get(f'val/q{qi}/max_abs_l1_error', 0.0) + float(v.sum().item())
                                sums['val/all/max_abs_l1_error'] = sums.get('val/all/max_abs_l1_error', 0.0) + float(v.sum().item())

                                v = max_rel_l1_error(a, b)
                                sums[f'val/q{qi}/max_rel_l1_error'] = sums.get(f'val/q{qi}/max_rel_l1_error', 0.0) + float(v.sum().item())
                                sums['val/all/max_rel_l1_error'] = sums.get('val/all/max_rel_l1_error', 0.0) + float(v.sum().item())

                                v = mean_abs_l1_error(a, b)
                                sums[f'val/q{qi}/mean_abs_l1_error'] = sums.get(f'val/q{qi}/mean_abs_l1_error', 0.0) + float(v.sum().item())
                                sums['val/all/mean_abs_l1_error'] = sums.get('val/all/mean_abs_l1_error', 0.0) + float(v.sum().item())

                                v = mean_rel_l1_error(a, b)
                                sums[f'val/q{qi}/mean_rel_l1_error'] = sums.get(f'val/q{qi}/mean_rel_l1_error', 0.0) + float(v.sum().item())
                                sums['val/all/mean_rel_l1_error'] = sums.get('val/all/mean_rel_l1_error', 0.0) + float(v.sum().item())

                                v = mean_l2_error(a, b)
                                sums[f'val/q{qi}/mean_l2_error'] = sums.get(f'val/q{qi}/mean_l2_error', 0.0) + float(v.sum().item())
                                sums['val/all/mean_l2_error'] = sums.get('val/all/mean_l2_error', 0.0) + float(v.sum().item())

                                v = root_mean_l2_error(a, b)
                                sums[f'val/q{qi}/root_mean_l2_error'] = sums.get(f'val/q{qi}/root_mean_l2_error', 0.0) + float(v.sum().item())
                                sums['val/all/root_mean_l2_error'] = sums.get('val/all/root_mean_l2_error', 0.0) + float(v.sum().item())

                                v = r2_score(a, b)
                                sums[f'val/q{qi}/r2'] = sums.get(f'val/q{qi}/r2', 0.0) + float(v.sum().item())
                                sums['val/all/r2'] = sums.get('val/all/r2', 0.0) + float(v.sum().item())

                                v = pearson_corr(a, b)
                                sums[f'val/q{qi}/pearson'] = sums.get(f'val/q{qi}/pearson', 0.0) + float(v.sum().item())
                                sums['val/all/pearson'] = sums.get('val/all/pearson', 0.0) + float(v.sum().item())

                                v = cosine_similarity(a, b)
                                sums[f'val/q{qi}/cosine'] = sums.get(f'val/q{qi}/cosine', 0.0) + float(v.sum().item())
                                sums['val/all/cosine'] = sums.get('val/all/cosine', 0.0) + float(v.sum().item())

                                v = peak_x_abs_error(a, b, reverse=False)
                                sums[f'val/q{qi}/peak_x_abs_error'] = sums.get(f'val/q{qi}/peak_x_abs_error', 0.0) + float(v.sum().item())
                                sums['val/all/peak_x_abs_error'] = sums.get('val/all/peak_x_abs_error', 0.0) + float(v.sum().item())

                                v = peak_x_abs_error(a, b, reverse=True)
                                sums[f'val/q{qi}/peak_x_abs_error_rev'] = sums.get(f'val/q{qi}/peak_x_abs_error_rev', 0.0) + float(v.sum().item())
                                sums['val/all/peak_x_abs_error_rev'] = sums.get('val/all/peak_x_abs_error_rev', 0.0) + float(v.sum().item())

                                v = peak_x_rel_error(a, b, reverse=False)
                                sums[f'val/q{qi}/peak_x_rel_error'] = sums.get(f'val/q{qi}/peak_x_rel_error', 0.0) + float(v.sum().item())
                                sums['val/all/peak_x_rel_error'] = sums.get('val/all/peak_x_rel_error', 0.0) + float(v.sum().item())

                                v = peak_x_rel_error(a, b, reverse=True)
                                sums[f'val/q{qi}/peak_x_rel_error_rev'] = sums.get(f'val/q{qi}/peak_x_rel_error_rev', 0.0) + float(v.sum().item())
                                sums['val/all/peak_x_rel_error_rev'] = sums.get('val/all/peak_x_rel_error_rev', 0.0) + float(v.sum().item())

                                v = peak_y_abs_error(a, b, reverse=False)
                                sums[f'val/q{qi}/peak_y_abs_error'] = sums.get(f'val/q{qi}/peak_y_abs_error', 0.0) + float(v.sum().item())
                                sums['val/all/peak_y_abs_error'] = sums.get('val/all/peak_y_abs_error', 0.0) + float(v.sum().item())

                                v = peak_y_abs_error(a, b, reverse=True)
                                sums[f'val/q{qi}/peak_y_abs_error_rev'] = sums.get(f'val/q{qi}/peak_y_abs_error_rev', 0.0) + float(v.sum().item())
                                sums['val/all/peak_y_abs_error_rev'] = sums.get('val/all/peak_y_abs_error_rev', 0.0) + float(v.sum().item())

                                v = peak_y_rel_error(a, b, reverse=False)
                                sums[f'val/q{qi}/peak_y_rel_error'] = sums.get(f'val/q{qi}/peak_y_rel_error', 0.0) + float(v.sum().item())
                                sums['val/all/peak_y_rel_error'] = sums.get('val/all/peak_y_rel_error', 0.0) + float(v.sum().item())

                                v = peak_y_rel_error(a, b, reverse=True)
                                sums[f'val/q{qi}/peak_y_rel_error_rev'] = sums.get(f'val/q{qi}/peak_y_rel_error_rev', 0.0) + float(v.sum().item())
                                sums['val/all/peak_y_rel_error_rev'] = sums.get('val/all/peak_y_rel_error_rev', 0.0) + float(v.sum().item())
        
        if self.ema is not None and use_ema:
            self.ema.restore()
        
        val_loss = total_loss / num_batches if num_batches > 0 else float('inf')

        out: Dict[str, float] = {
            'val/loss': float(val_loss),
        }

        if self.criterion.__class__.__name__ == "MSELossWithPhysics":
            denom = float(num_batches) if num_batches > 0 else 1.0
            out['val/loss_m'] = float(phys_loss_sum_m / denom)
            out['val/loss_p'] = float(phys_loss_sum_p / denom)
            out['val/loss_E'] = float(phys_loss_sum_E / denom)
            out['val/loss_l2'] = float(phys_loss_sum_l2 / denom)

        if num_samples > 0:
            for k, v in sums.items():
                if k.startswith('val/'):
                    if k.startswith('val/all/'):
                        out[k] = float(v / num_seq_samples) if num_seq_samples > 0 else float('nan')
                    else:
                        out[k] = float(v / num_samples)

        return out
    
    def train(self) -> Dict:
        """
        Returns: Dict 训练日志
        """
        
        exporter_cfg: DictConfig = self.config.get('exporter', {})
        save_interval: int = exporter_cfg.get('save_per_updates', 10)
        save_best: bool = exporter_cfg.get('save_best', True)

        epochs = self.optim_cfg.get('epochs', 2000)
        patience = self.optim_cfg.get('patience', 200)  # 默认早停耐心值
        
        output_dir = Path(exporter_cfg.get('out_dir', 'ckpts/debug'))
        output_dir.mkdir(parents=True, exist_ok=True)
        
        if self.use_wandb:
            # zjt 改装
            if self.use_existing_run:
                if wandb.run is None:
                    raise RuntimeError(
                        "use_existing_run=True but no active wandb.run found! "
                        "Make sure wandb.init() was called before creating the trainer."
                    )
            else:
                wandb.init(
                    project=self.wandb_config.get('project', 'ICF_ML'),
                    name=self.wandb_config.get('name', f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}"),
                    mode=self.wandb_config.get('mode', 'offline'),
                    notes=self.wandb_config.get('notes', ''),
                    resume='allow' if self.wandb_config.get('resume_id') else None,
                    id=self.wandb_config.get('resume_id'),
                )
            
            if not self.use_existing_run:
                wandb.config.update({
                    'epochs': epochs,
                    'batch_size': self.train_loader.batch_size,
                    'learning_rate': self.optim_cfg.get('learning_rate', 5e-4),
                    'grad_accumulation_steps': self.grad_accumulation_steps,
                    'use_ema': self.use_ema,
                })
        
        patience_counter = 0
        num_updates = 0
        actual_epochs = 0
        last_val_loss: Optional[float] = None
        last_train_update_loss: Optional[float] = None
        pbar = trange(epochs, desc="Train", unit="epoch")
        
        for epoch in pbar:
            actual_epochs = epoch + 1
            current_lr = self.optimizer.param_groups[0]['lr']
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
                if isinstance(batch, dict):
                    inputs = self.parse_batch_input(batch)
                    targets = self.parse_batch_target(batch)
                else:
                    inputs, targets = batch

                with self.accelerator.accumulate(self.model):
                    outputs = self.model(inputs)

                    match self.criterion.__class__.__name__:
                        case "MSELossWithPhysics":
                            loss_tuple = self.criterion(outputs, batch)
                            loss = loss_tuple[0]
                        case "MSELoss":
                            loss = self.criterion(outputs, targets)

                    _lv = loss.detach().float().item()
                    if _lv != _lv or _lv == float('inf') or _lv > self.loss_anomaly_threshold:
                        logger.warning(
                            f"[Epoch {epoch+1} Batch {batch_idx}] Anomalous loss={_lv:.6e}, skipping update"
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
                        self.accelerator.clip_grad_norm_(
                            self.model.parameters(), self.max_grad_norm
                        )
                        self.optimizer.step()
                        self.optimizer.zero_grad()

                        if self.ema is not None:
                            self.ema.update()

                        micro_count = int(step_loss_count)
                        if micro_count <= 0:
                            micro_count = 1

                        update_loss = step_loss_sum / micro_count
                        last_train_update_loss = update_loss

                        update_loss_m = None
                        update_loss_p = None
                        update_loss_E = None
                        update_loss_l2 = None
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
                            wandb_log_dict = {
                                'epoch': epoch + 1,
                                'update': num_updates,
                                'lr': current_lr,
                                'train/loss': update_loss,
                            }
                            if self.criterion.__class__.__name__ == "MSELossWithPhysics":
                                wandb_log_dict['train/loss_m'] = float(update_loss_m) if update_loss_m is not None else float('nan')
                                wandb_log_dict['train/loss_p'] = float(update_loss_p) if update_loss_p is not None else float('nan')
                                wandb_log_dict['train/loss_E'] = float(update_loss_E) if update_loss_E is not None else float('nan')
                                wandb_log_dict['train/loss_l2'] = float(update_loss_l2) if update_loss_l2 is not None else float('nan')
                            wandb.log(
                                wandb_log_dict,
                                step=global_step,
                            )

                        if save_interval and num_updates % int(save_interval) == 0:
                            val_metrics = self.validate(use_ema=self.use_ema)
                            val_loss = float(val_metrics.get('val/loss', float('inf')))
                            last_val_loss = val_loss
                            self.val_losses.append(val_loss)

                            if self.use_wandb:
                                # zjt 改装
                                global_step = num_updates + self.calibration_epoch_offset
                                log_dict: Dict[str, float] = {}
                                for key, value in val_metrics.items():
                                    log_dict[re.sub(r'val/', '', key)] = value
                                log_dict.update({
                                    'epoch': epoch + 1,
                                    'update': num_updates,
                                    'loss_ratio': val_loss / update_loss if update_loss > 0 else 0,
                                })
                                wandb.log(
                                    log_dict,
                                    step=global_step,
                                )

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

                                    model_path = output_dir / 'best_model.pth'
                                    checkpoint = {
                                        'epoch': epoch + 1,
                                        'update': num_updates,
                                        'model_state_dict': self.best_model_state,
                                        'best_val_loss': self.best_val_loss,
                                    }
                                    if self.ema is not None:
                                        checkpoint['ema_state_dict'] = self.ema.shadow
                                    torch.save(checkpoint, model_path)
                                    self.accelerator.print(f"Best model saved to {model_path}")
                            else:
                                patience_counter += 1

                            keep_last_n = exporter_cfg.get('keep_last_n_checkpoints', 10)
                            if keep_last_n != 0:
                                ckpt_dir = output_dir / f'checkpoint_update_{num_updates}'
                                self.save_checkpoints(str(ckpt_dir))

                                if keep_last_n > 0 and self.accelerator.is_main_process:
                                    checkpoints = sorted(output_dir.glob('checkpoint_update_*'))
                                    if len(checkpoints) > keep_last_n:
                                        import shutil
                                        for old_ckpt in checkpoints[:-keep_last_n]:
                                            if old_ckpt.is_dir():
                                                shutil.rmtree(old_ckpt)

                            if patience_counter >= patience:
                                self.accelerator.print(f"Early stopping at epoch {epoch+1}, update {num_updates}")
                                early_stop = True

                if early_stop:
                    break

            train_loss = (total_epoch_loss / num_epoch_updates) if num_epoch_updates > 0 else 0.0
            self.train_losses.append(float(train_loss))

            self.accelerator.wait_for_everyone()
            pbar.set_postfix({
                'train_loss': f'{train_loss:.6f}',
                'val_loss': f'{last_val_loss:.6f}' if last_val_loss is not None else 'n/a',
                'best_val': f'{self.best_val_loss:.6f}',
                'lr': f'{current_lr:.2e}',
                'patience': f'{patience_counter}/{patience}',
                'update_loss': f'{last_train_update_loss:.6f}' if last_train_update_loss is not None else 'n/a',
                'updates': f'{num_updates}',
            })

            self.scheduler.step()

            if early_stop:
                break
        
        pbar.close()
        
        if self.use_wandb and self.accelerator.is_main_process:
            wandb.run.summary['best_val_loss'] = self.best_val_loss

            if not self.use_existing_run:
                wandb.finish()
        
        self.accelerator.print(f"Training completed! Best val loss: {self.best_val_loss:.6f}")
        
        return {
            'best_val_loss': self.best_val_loss,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'learning_rates': self.learning_rates,
            'total_updates': num_updates,  # Total number of gradient updates
            'actual_epochs': actual_epochs,  # Actual number of epochs completed
        }

    def parse_batch_input(self, batch: Dict) -> torch.Tensor:
        """这是一个抽象方法，不同的 MLP 需要实现这个函数，来解析 batch 输入"""
        raise NotImplementedError
        pass

    def parse_batch_target(self, batch: Dict) -> torch.Tensor:
        """这是一个抽象方法，不同的 MLP 需要实现这个函数，来解析 batch target"""
        raise NotImplementedError
        pass
        

class VanillaMLPTrainer(MLPTrainer):
    def __init__(
        self, 
        model: nn.Module, 
        criterion: nn.Module, 
        train_loader: DataLoader, 
        val_loader: DataLoader, 
        omega_args: DictConfig,
        init_ckpt: Optional[str] = None,
    ):
        super().__init__(model, criterion, train_loader, val_loader, omega_args, init_ckpt=init_ckpt)

    def parse_batch_input(self, batch: Dict) -> torch.Tensor:
        match self.criterion.__class__.__name__:
            case "MSELoss":
                laser_waveform = batch['laser_waveform']
                target_params = batch['target_params']
                return torch.cat([laser_waveform, target_params], dim=1)
            case "MSELossWithPhysics":
                laser_waveform = batch['laser_waveform']
                target_params = batch['target_params']
                return torch.cat([laser_waveform, target_params], dim=1)
            case _:
                return NotImplementedError

    def parse_batch_target(self, batch: Dict) -> torch.Tensor:
        match self.criterion.__class__.__name__:
            case "MSELoss":
                targets = batch['output']
                return targets
            case "MSELossWithPhysics":
                targets = [
                    batch["new_ablation_mass_avg_density"] / GLOBAL_SCALE["new_ablation_mass_avg_density"],
                    batch["new_ablation_mass_avg_velocity"] / GLOBAL_SCALE["new_ablation_mass_avg_velocity"],
                    batch["new_ablation_mass_avg_temperature"] / GLOBAL_SCALE["new_ablation_mass_avg_temperature"],
                    batch["ablation_boundary"] / GLOBAL_SCALE["ablation_boundary"],
                    batch["new_ablation_boundary_radius"] / GLOBAL_SCALE["new_ablation_boundary_radius"]
                ]
                targets = torch.cat(targets, dim=1)
                return targets
            case _:
                return NotImplementedError
    
class ResMLPTrainer(MLPTrainer):
    def __init__(
        self, 
        model: nn.Module, 
        criterion: nn.Module, 
        train_loader: DataLoader, 
        val_loader: DataLoader, 
        omega_args: DictConfig,
        init_ckpt: Optional[str] = None,
    ):
        super().__init__(model, criterion, train_loader, val_loader, omega_args, init_ckpt=init_ckpt)

    def parse_batch_input(self, batch: Dict) -> torch.Tensor:
        match self.criterion.__class__.__name__:
            case "MSELoss":
                laser_waveform = batch['laser_waveform']
                target_params = batch['target_params']
                return torch.cat([laser_waveform, target_params], dim=1)
            case "MSELossWithPhysics":
                laser_waveform = batch['laser_waveform']
                target_params = batch['target_params']
                return torch.cat([laser_waveform, target_params], dim=1)
            case _:
                return NotImplementedError

    def parse_batch_target(self, batch: Dict) -> torch.Tensor:
        match self.criterion.__class__.__name__:
            case "MSELoss":
                targets = batch['output']
                return targets
            case "MSELossWithPhysics":
                targets = [
                    batch["new_ablation_mass_avg_density"] / GLOBAL_SCALE["new_ablation_mass_avg_density"],
                    batch["new_ablation_mass_avg_velocity"] / GLOBAL_SCALE["new_ablation_mass_avg_velocity"],
                    batch["new_ablation_mass_avg_temperature"] / GLOBAL_SCALE["new_ablation_mass_avg_temperature"],
                    batch["ablation_boundary"] / GLOBAL_SCALE["ablation_boundary"],
                    batch["new_ablation_boundary_radius"] / GLOBAL_SCALE["new_ablation_boundary_radius"]
                ]
                targets = torch.cat(targets, dim=1)
                return targets
            case _:
                return NotImplementedError

class ConvMLPTrainer(MLPTrainer):
    def __init__(
        self, 
        model: nn.Module, 
        criterion: nn.Module, 
        train_loader: DataLoader, 
        val_loader: DataLoader, 
        omega_args: DictConfig,
        init_ckpt: Optional[str] = None,
    ):
        super().__init__(model, criterion, train_loader, val_loader, omega_args, init_ckpt=init_ckpt)

    def parse_batch_input(self, batch: Dict) -> torch.Tensor:
        match self.criterion.__class__.__name__:
            case "MSELoss":
                laser_waveform = batch['laser_waveform']
                target_params = batch['target_params']
                return torch.cat([laser_waveform, target_params], dim=1)
            case "MSELossWithPhysics":
                laser_waveform = batch['laser_waveform']
                target_params = batch['target_params']
                return torch.cat([laser_waveform, target_params], dim=1)
            case _:
                return NotImplementedError

    def parse_batch_target(self, batch: Dict) -> torch.Tensor:
        match self.criterion.__class__.__name__:
            case "MSELoss":
                targets = batch['output']
                return targets
            case "MSELossWithPhysics":
                targets = [
                    batch["new_ablation_mass_avg_density"] / GLOBAL_SCALE["new_ablation_mass_avg_density"],
                    batch["new_ablation_mass_avg_velocity"] / GLOBAL_SCALE["new_ablation_mass_avg_velocity"],
                    batch["new_ablation_mass_avg_temperature"] / GLOBAL_SCALE["new_ablation_mass_avg_temperature"],
                    batch["ablation_boundary"] / GLOBAL_SCALE["ablation_boundary"],
                    batch["new_ablation_boundary_radius"] / GLOBAL_SCALE["new_ablation_boundary_radius"]
                ]
                targets = torch.cat(targets, dim=1)
                return targets
            case _:
                return NotImplementedError

class AttentionMLPTrainer(MLPTrainer):
    def __init__(
        self, 
        model: nn.Module, 
        criterion: nn.Module, 
        train_loader: DataLoader, 
        val_loader: DataLoader, 
        omega_args: DictConfig,
        init_ckpt: Optional[str] = None,
    ):
        super().__init__(model, criterion, train_loader, val_loader, omega_args, init_ckpt=init_ckpt)

    def parse_batch_input(self, batch: Dict) -> torch.Tensor:
        match self.criterion.__class__.__name__:
            case "MSELoss":
                laser_waveform = batch['laser_waveform']
                target_params = batch['target_params']
                return torch.cat([laser_waveform, target_params], dim=1)
            case "MSELossWithPhysics":
                laser_waveform = batch['laser_waveform']
                target_params = batch['target_params']
                return torch.cat([laser_waveform, target_params], dim=1)
            case _:
                return NotImplementedError

    def parse_batch_target(self, batch: Dict) -> torch.Tensor:
        match self.criterion.__class__.__name__:
            case "MSELoss":
                targets = batch['output']
                return targets
            case "MSELossWithPhysics":
                targets = [
                    batch["new_ablation_mass_avg_density"] / GLOBAL_SCALE["new_ablation_mass_avg_density"],
                    batch["new_ablation_mass_avg_velocity"] / GLOBAL_SCALE["new_ablation_mass_avg_velocity"],
                    batch["new_ablation_mass_avg_temperature"] / GLOBAL_SCALE["new_ablation_mass_avg_temperature"],
                    batch["ablation_boundary"] / GLOBAL_SCALE["ablation_boundary"],
                    batch["new_ablation_boundary_radius"] / GLOBAL_SCALE["new_ablation_boundary_radius"]
                ]
                targets = torch.cat(targets, dim=1)
                return targets
            case _:
                return NotImplementedError