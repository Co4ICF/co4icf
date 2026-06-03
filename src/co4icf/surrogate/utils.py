from typing import Dict

import torch
import torch.nn as nn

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


def max_abs_l1_error(seq1: torch.Tensor, seq2: torch.Tensor) -> torch.Tensor:
    a, squeeze = _as_2d_float(seq1)
    b, _ = _as_2d_float(seq2)
    value = torch.max(torch.abs(a - b), dim=1).values
    return value[0] if squeeze else value


def max_rel_l1_error(seq1: torch.Tensor, seq2: torch.Tensor) -> torch.Tensor:
    a, squeeze = _as_2d_float(seq1)
    b, _ = _as_2d_float(seq2)
    value = torch.max(torch.abs(a - b) / torch.clamp(torch.abs(a), min=_EPS), dim=1).values
    return value[0] if squeeze else value


def mean_abs_l1_error(seq1: torch.Tensor, seq2: torch.Tensor) -> torch.Tensor:
    a, squeeze = _as_2d_float(seq1)
    b, _ = _as_2d_float(seq2)
    value = torch.mean(torch.abs(a - b), dim=1)
    return value[0] if squeeze else value


def mean_rel_l1_error(seq1: torch.Tensor, seq2: torch.Tensor) -> torch.Tensor:
    a, squeeze = _as_2d_float(seq1)
    b, _ = _as_2d_float(seq2)
    value = torch.mean(torch.abs(a - b) / torch.clamp(torch.abs(a), min=_EPS), dim=1)
    return value[0] if squeeze else value


def mean_l2_error(seq1: torch.Tensor, seq2: torch.Tensor) -> torch.Tensor:
    a, squeeze = _as_2d_float(seq1)
    b, _ = _as_2d_float(seq2)
    value = torch.mean((a - b) ** 2, dim=1)
    return value[0] if squeeze else value


def root_mean_l2_error(seq1: torch.Tensor, seq2: torch.Tensor) -> torch.Tensor:
    a, squeeze = _as_2d_float(seq1)
    b, _ = _as_2d_float(seq2)
    value = torch.sqrt(torch.mean((a - b) ** 2, dim=1) + _EPS)
    return value[0] if squeeze else value


def r2_score(seq1: torch.Tensor, seq2: torch.Tensor) -> torch.Tensor:
    a, squeeze = _as_2d_float(seq1)
    b, _ = _as_2d_float(seq2)
    ss_res = torch.sum((a - b) ** 2, dim=1)
    ss_tot = torch.sum((a - torch.mean(a, dim=1, keepdim=True)) ** 2, dim=1)
    value = 1.0 - (ss_res / torch.clamp(ss_tot, min=_EPS))
    return value[0] if squeeze else value


def pearson_corr(seq1: torch.Tensor, seq2: torch.Tensor) -> torch.Tensor:
    a, squeeze = _as_2d_float(seq1)
    b, _ = _as_2d_float(seq2)
    a0 = a - torch.mean(a, dim=1, keepdim=True)
    b0 = b - torch.mean(b, dim=1, keepdim=True)
    denom = torch.clamp(
        torch.sqrt(torch.sum(a0**2, dim=1)) * torch.sqrt(torch.sum(b0**2, dim=1)),
        min=_EPS,
    )
    value = torch.sum(a0 * b0, dim=1) / denom
    return value[0] if squeeze else value


def cosine_similarity(seq1: torch.Tensor, seq2: torch.Tensor) -> torch.Tensor:
    a, squeeze = _as_2d_float(seq1)
    b, _ = _as_2d_float(seq2)
    denom = torch.clamp(torch.linalg.norm(a, dim=1) * torch.linalg.norm(b, dim=1), min=_EPS)
    value = torch.sum(a * b, dim=1) / denom
    return value[0] if squeeze else value


def peak_x_abs_error(seq1: torch.Tensor, seq2: torch.Tensor, reverse: bool = False) -> torch.Tensor:
    a, squeeze = _as_2d_float(seq1)
    b, _ = _as_2d_float(seq2)
    if reverse:
        ia = torch.argmin(a, dim=1)
        ib = torch.argmin(b, dim=1)
    else:
        ia = torch.argmax(a, dim=1)
        ib = torch.argmax(b, dim=1)
    value = torch.abs(ia.to(torch.float32) - ib.to(torch.float32))
    return value[0] if squeeze else value


def peak_x_rel_error(seq1: torch.Tensor, seq2: torch.Tensor, reverse: bool = False) -> torch.Tensor:
    a, squeeze = _as_2d_float(seq1)
    b, _ = _as_2d_float(seq2)
    abs_err = peak_x_abs_error(a, b, reverse)
    seq_len = torch.tensor(float(a.shape[1]), device=a.device, dtype=torch.float32)
    value = abs_err / torch.clamp(seq_len, min=1.0)
    return value[0] if squeeze else value


def peak_y_abs_error(seq1: torch.Tensor, seq2: torch.Tensor, reverse: bool = False) -> torch.Tensor:
    a, squeeze = _as_2d_float(seq1)
    b, _ = _as_2d_float(seq2)
    if reverse:
        ya = torch.min(a, dim=1).values
        yb = torch.min(b, dim=1).values
    else:
        ya = torch.max(a, dim=1).values
        yb = torch.max(b, dim=1).values
    value = torch.abs(ya - yb)
    return value[0] if squeeze else value


def peak_y_rel_error(seq1: torch.Tensor, seq2: torch.Tensor, reverse: bool = False) -> torch.Tensor:
    a, squeeze = _as_2d_float(seq1)
    b, _ = _as_2d_float(seq2)
    if reverse:
        ref = torch.abs(torch.min(a, dim=1).values)
    else:
        ref = torch.abs(torch.max(a, dim=1).values)
    abs_err = peak_y_abs_error(a, b, reverse)
    value = abs_err / torch.clamp(ref, min=_EPS)
    return value[0] if squeeze else value


class EMA:
    """Exponential Moving Average for model parameters."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.model = model
        self.decay = decay
        self.shadow: Dict = {}
        self.backup: Dict = {}
        self.register()

    def register(self) -> None:
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self) -> None:
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()

    def apply_shadow(self) -> None:
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                self.backup[name] = param.data
                param.data = self.shadow[name]

    def restore(self) -> None:
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.backup
                param.data = self.backup[name]
        self.backup = {}


class WarmupCosineScheduler:
    """Warmup + cosine decay scheduler."""

    def __init__(self, optimizer, warmup_epochs, total_epochs, min_lr=1e-6, base_lr=1e-3):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        self.base_lr = base_lr
        self.current_epoch = 0

        from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

        warmup_scheduler = LinearLR(
            optimizer,
            start_factor=1.0 / warmup_epochs,
            end_factor=1.0,
            total_iters=warmup_epochs,
        )
        cosine_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=total_epochs - warmup_epochs,
            eta_min=min_lr,
        )
        self.scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_epochs],
        )

    def step(self):
        self.scheduler.step()
        self.current_epoch += 1
        return self.optimizer.param_groups[0]["lr"]
