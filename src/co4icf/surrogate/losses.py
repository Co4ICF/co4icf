import logging

import torch
import torch.nn as nn
from omegaconf import DictConfig

from src.co4icf.pipeline.schema import GLOBAL_SCALE

logger = logging.getLogger(__name__)

EV_TO_ERG = 1.602176634e-12
AMU_TO_G = 1.66053906660e-24
MION_G = 2.5 * AMU_TO_G


class MSELossWithPhysics(nn.Module):
    """Physics-constrained MSE loss used by the NAR surrogate."""

    def __init__(self, config: DictConfig, input_scalers=None, output_scalers=GLOBAL_SCALE):
        super().__init__()
        self.config = config
        self.criterion: nn.Module = nn.MSELoss()
        self.input_scalers = input_scalers
        self.output_scalers = output_scalers

    def calculate_mass(self, layer_mass: torch.Tensor, output_boundary_index: torch.Tensor):
        batch_size, num_layers = layer_mass.shape
        cumsum_mass = torch.cumsum(layer_mass, dim=1)
        zeros = torch.zeros((batch_size, 1), device=layer_mass.device, dtype=layer_mass.dtype)
        padded_cumsum = torch.cat([zeros, cumsum_mass], dim=1)

        idx = output_boundary_index.float().clamp(0, num_layers)
        idx_floor = idx.floor().long().clamp(0, num_layers)
        idx_ceil = (idx_floor + 1).clamp(0, num_layers)
        weight = idx - idx_floor.float()

        mass_floor = torch.gather(padded_cumsum, 1, idx_floor)
        mass_ceil = torch.gather(padded_cumsum, 1, idx_ceil)
        return mass_floor * (1.0 - weight) + mass_ceil * weight

    def _m_grad_norm(self, laser_waveform: torch.Tensor) -> torch.Tensor:
        safe_laser = (torch.relu(laser_waveform) + 1e-6) * GLOBAL_SCALE["LPOWER"]
        term1 = 1.3e6
        term2 = (1.0 / 2.0) ** (2.0 / 3.0)
        term3 = (0.35 / safe_laser) ** (4.0 / 3.0)
        term4 = (1.0e15 / safe_laser) ** (1.0 / 3.0)
        return term1 * term2 * term3 * term4

    def forward(self, outputs, batch_dict):
        model_dtype = outputs.dtype
        phys_dtype = torch.float32
        step = 160

        output_v_c = outputs[:, 1 * step : 2 * step]
        output_boundary_index = outputs[:, 3 * step : 4 * step]

        laser_waveform = batch_dict["laser_waveform"].to(dtype=phys_dtype)
        layer_mass = batch_dict["layer_mass"].to(dtype=phys_dtype)
        ablation_boundary = batch_dict["ablation_boundary"].to(dtype=phys_dtype)
        boundary_ion_temperature = batch_dict["boundary_ion_temperature"].to(dtype=phys_dtype)
        mass_avg_density = batch_dict["new_ablation_mass_avg_density"].to(dtype=phys_dtype)
        mass_avg_velocity = batch_dict["new_ablation_mass_avg_velocity"].to(dtype=phys_dtype)
        mass_avg_temperature = batch_dict["new_ablation_mass_avg_temperature"].to(dtype=phys_dtype)
        ablation_boundary_radius = batch_dict["new_ablation_boundary_radius"].to(dtype=phys_dtype)

        if self.output_scalers is not None:
            gt_mass_avg_density = mass_avg_density / self.output_scalers.get("new_ablation_mass_avg_density", 1.0)
            gt_mass_avg_velocity = mass_avg_velocity / self.output_scalers.get("new_ablation_mass_avg_velocity", 1.0)
            gt_mass_avg_temperature = (
                mass_avg_temperature / self.output_scalers.get("new_ablation_mass_avg_temperature", 1.0)
            )
            gt_ablation_boundary = ablation_boundary / self.output_scalers.get("ablation_boundary", 1.0)
            gt_ablation_boundary_radius = (
                ablation_boundary_radius / self.output_scalers.get("new_ablation_boundary_radius", 1.0)
            )
        else:
            gt_mass_avg_density = mass_avg_density
            gt_mass_avg_velocity = mass_avg_velocity
            gt_mass_avg_temperature = mass_avg_temperature
            gt_ablation_boundary = ablation_boundary
            gt_ablation_boundary_radius = ablation_boundary_radius

        new_targets = [
            gt_mass_avg_density,
            gt_mass_avg_velocity,
            gt_mass_avg_temperature,
            gt_ablation_boundary,
            gt_ablation_boundary_radius,
        ]

        if self.config.is_debug:
            for i, target in enumerate(new_targets):
                logger.info("Target %d shape: %s", i, target.shape)
                logger.info("Target %d max: %s", i, target.max().item())
                logger.info("Target %d min: %s", i, target.min().item())
                logger.info("Target %d mean: %s", i, target.mean().item())

        new_targets = torch.cat(new_targets, dim=1).to(dtype=model_dtype)

        loss_l2 = self.criterion(outputs, new_targets).float()
        loss = loss_l2

        phys_boundary_index = (
            output_boundary_index.float() * float(self.output_scalers.get("ablation_boundary", 1.0))
        ).to(dtype=phys_dtype)
        phys_v_scale = float(self.output_scalers.get("new_ablation_mass_avg_velocity", 1.0))
        phys_v = (output_v_c.float() * phys_v_scale).to(dtype=phys_dtype)

        loss_m = torch.tensor(0.0, device=outputs.device, dtype=phys_dtype)
        loss_p = torch.tensor(0.0, device=outputs.device, dtype=phys_dtype)
        loss_E = torch.tensor(0.0, device=outputs.device, dtype=phys_dtype)

        lambda_m = self.config.optim.loss_lambdas.get("loss_m", 0.0)
        lambda_p = self.config.optim.loss_lambdas.get("loss_p", 0.0)
        lambda_E = self.config.optim.loss_lambdas.get("loss_E", 0.0)

        mass = self.calculate_mass(layer_mass, phys_boundary_index)
        dotm_A = self._m_grad_norm(laser_waveform)
        dotM_abl = dotm_A * 4 * torch.pi * (ablation_boundary_radius**2)
        dt = 0.05e-9

        mass_target_curve = torch.cumsum(dotM_abl, dim=1) * dt
        mass_init = layer_mass.sum(dim=1, keepdim=True)
        mass_limit = torch.clamp(mass_init - mass_target_curve, min=0.0)
        mass_violation = torch.relu(mass - mass_limit)
        loss_m = torch.mean(mass_violation**2)

        u_ex = 2 * torch.sqrt(torch.clamp(boundary_ion_temperature, min=0.0) * EV_TO_ERG / MION_G)
        p = -mass * phys_v
        p_confine = torch.cumsum(dotM_abl * u_ex, dim=1) * dt
        p_violation = torch.relu(p - p_confine)
        loss_p = torch.mean(p_violation**2)

        eps = torch.tensor(1e-12, device=outputs.device, dtype=phys_dtype)
        u_imp = torch.cumsum(u_ex * dotM_abl / (mass_limit + eps), dim=1) * dt
        energy = 0.5 * mass * (phys_v**2)
        energy_limit = 0.5 * mass_limit * (u_imp**2)
        energy_violation = torch.relu(energy - energy_limit)
        loss_E = torch.mean(energy_violation**2)

        loss = loss + float(lambda_m) * loss_m + float(lambda_p) * loss_p + float(lambda_E) * loss_E
        return loss.float(), loss_m.float(), loss_p.float(), loss_E.float(), loss_l2.float()
