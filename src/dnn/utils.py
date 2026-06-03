import torch
import torch.nn as nn
from typing import Dict

_EPS = 1e-8

def _as_2d_float(x: torch.Tensor) -> tuple[torch.Tensor, bool]:
    t = torch.as_tensor(x, dtype=torch.float32)
    if t.ndim == 0:
        return t.reshape(1, 1), True
    if t.ndim == 1:
        return t.reshape(1, -1), True
    return t.reshape(t.shape[0], -1), False

def _to_2d_float(x: torch.Tensor) -> torch.Tensor:
    t = torch.as_tensor(x, dtype=torch.float32)
    if t.ndim == 0:
        return t.reshape(1, 1)
    if t.ndim == 1:
        return t.reshape(1, -1)
    return t.reshape(t.shape[0], -1)

# Bacic

def max_abs_l1_error(seq1: torch.Tensor, seq2: torch.Tensor) -> torch.Tensor:
    a, squeeze = _as_2d_float(seq1)
    b, _ = _as_2d_float(seq2)
    v = torch.max(torch.abs(a - b), dim=1).values
    return v[0] if squeeze else v

def max_rel_l1_error(seq1: torch.Tensor, seq2: torch.Tensor) -> torch.Tensor:
    a, squeeze = _as_2d_float(seq1)
    b, _ = _as_2d_float(seq2)
    v = torch.max(torch.abs(a - b) / torch.clamp(torch.abs(a), min=_EPS), dim=1).values
    return v[0] if squeeze else v

def mean_abs_l1_error(seq1: torch.Tensor, seq2: torch.Tensor) -> torch.Tensor:
    a, squeeze = _as_2d_float(seq1)
    b, _ = _as_2d_float(seq2)
    v = torch.mean(torch.abs(a - b), dim=1)
    return v[0] if squeeze else v

def mean_rel_l1_error(seq1: torch.Tensor, seq2: torch.Tensor) -> torch.Tensor:
    a, squeeze = _as_2d_float(seq1)
    b, _ = _as_2d_float(seq2)
    v = torch.mean(torch.abs(a - b) / torch.clamp(torch.abs(a), min=_EPS), dim=1)
    return v[0] if squeeze else v

def mean_l2_error(seq1: torch.Tensor, seq2: torch.Tensor) -> torch.Tensor:
    a, squeeze = _as_2d_float(seq1)
    b, _ = _as_2d_float(seq2)
    v = torch.mean((a - b) ** 2, dim=1)
    return v[0] if squeeze else v

def root_mean_l2_error(seq1: torch.Tensor, seq2: torch.Tensor) -> torch.Tensor:
    a, squeeze = _as_2d_float(seq1)
    b, _ = _as_2d_float(seq2)
    v = torch.sqrt(torch.mean((a - b) ** 2, dim=1) + _EPS)
    return v[0] if squeeze else v

# 相关性度量

def r2_score(seq1: torch.Tensor, seq2: torch.Tensor) -> torch.Tensor:
    a, squeeze = _as_2d_float(seq1)
    b, _ = _as_2d_float(seq2)
    ss_res = torch.sum((a - b) ** 2, dim=1)
    ss_tot = torch.sum((a - torch.mean(a, dim=1, keepdim=True)) ** 2, dim=1)
    v = 1.0 - (ss_res / torch.clamp(ss_tot, min=_EPS))
    return v[0] if squeeze else v


def pearson_corr(seq1: torch.Tensor, seq2: torch.Tensor) -> torch.Tensor:
    a, squeeze = _as_2d_float(seq1)
    b, _ = _as_2d_float(seq2)
    a0 = a - torch.mean(a, dim=1, keepdim=True)
    b0 = b - torch.mean(b, dim=1, keepdim=True)
    denom = torch.clamp(
        torch.sqrt(torch.sum(a0 ** 2, dim=1)) * torch.sqrt(torch.sum(b0 ** 2, dim=1)),
        min=_EPS,
    )
    v = torch.sum(a0 * b0, dim=1) / denom
    return v[0] if squeeze else v


def cosine_similarity(seq1: torch.Tensor, seq2: torch.Tensor) -> torch.Tensor:
    a, squeeze = _as_2d_float(seq1)
    b, _ = _as_2d_float(seq2)
    denom = torch.clamp(torch.linalg.norm(a, dim=1) * torch.linalg.norm(b, dim=1), min=_EPS)
    v = torch.sum(a * b, dim=1) / denom
    return v[0] if squeeze else v

# peak error

def peak_x_abs_error(seq1: torch.Tensor, seq2: torch.Tensor, reverse: bool = False) -> torch.Tensor:
    a, squeeze = _as_2d_float(seq1)
    b, _ = _as_2d_float(seq2)
    if reverse:
        ia = torch.argmin(a, dim=1)
        ib = torch.argmin(b, dim=1)
    else:
        ia = torch.argmax(a, dim=1)
        ib = torch.argmax(b, dim=1)
    v = torch.abs(ia.to(torch.float32) - ib.to(torch.float32))
    return v[0] if squeeze else v


def peak_x_rel_error(seq1: torch.Tensor, seq2: torch.Tensor, reverse: bool = False) -> torch.Tensor:
    a, squeeze = _as_2d_float(seq1)
    b, _ = _as_2d_float(seq2)
    abs_err = peak_x_abs_error(a, b, reverse)
    seq_len = torch.tensor(float(a.shape[1]), device=a.device, dtype=torch.float32)
    v = abs_err / torch.clamp(seq_len, min=1.0)
    return v[0] if squeeze else v

def peak_y_abs_error(seq1: torch.Tensor, seq2: torch.Tensor, reverse: bool = False) -> torch.Tensor:
    a, squeeze = _as_2d_float(seq1)
    b, _ = _as_2d_float(seq2)
    if reverse:
        ya = torch.min(a, dim=1).values
        yb = torch.min(b, dim=1).values
    else:
        ya = torch.max(a, dim=1).values
        yb = torch.max(b, dim=1).values
    v = torch.abs(ya - yb)
    return v[0] if squeeze else v

def peak_y_rel_error(seq1: torch.Tensor, seq2: torch.Tensor, reverse: bool = False) -> torch.Tensor:
    a, squeeze = _as_2d_float(seq1)
    b, _ = _as_2d_float(seq2)
    if reverse:
        ref = torch.abs(torch.min(a, dim=1).values)
    else:
        ref = torch.abs(torch.max(a, dim=1).values)
    abs_err = peak_y_abs_error(a, b, reverse)
    v = abs_err / torch.clamp(ref, min=_EPS)
    return v[0] if squeeze else v


class EMA:
    """指数移动平均(Exponential Moving Average)，用于稳定模型参数"""
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.model = model
        self.decay = decay
        self.shadow : Dict = {}
        self.backup : Dict = {}
        self.register()
    
    def register(self):
        """注册模型参数"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    def update(self):
        """更新EMA参数"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()
    
    def apply_shadow(self):
        """应用EMA参数到模型"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                self.backup[name] = param.data
                param.data = self.shadow[name]
    
    def restore(self):
        """恢复原始参数"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.backup
                param.data = self.backup[name]
        self.backup = {}


class WarmupCosineScheduler:
    """带预热的余弦退火学习率调度器 - 使用PyTorch内置实现"""
    def __init__(self, optimizer, warmup_epochs, total_epochs, min_lr=1e-6, base_lr=1e-3):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        self.base_lr = base_lr
        self.current_epoch = 0
        
        # 使用PyTorch内置的SequentialLR组合warmup和cosine annealing
        from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
        
        # Warmup调度器：从0线性增加到base_lr
        warmup_scheduler = LinearLR(
            optimizer,
            start_factor=1.0 / warmup_epochs,
            end_factor=1.0,
            total_iters=warmup_epochs
        )
        
        # Cosine annealing调度器
        cosine_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=total_epochs - warmup_epochs,
            eta_min=min_lr
        )
        
        # 组合两个调度器
        self.scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_epochs]
        )
    
    def step(self):
        """更新学习率"""
        self.scheduler.step()
        self.current_epoch += 1
        return self.optimizer.param_groups[0]['lr']
