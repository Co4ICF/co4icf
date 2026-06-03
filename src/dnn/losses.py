import os
import logging
from tqdm import tqdm
from datetime import datetime
from typing import Dict, Optional, Tuple, List

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from omegaconf import DictConfig
from accelerate import Accelerator

import matplotlib
import matplotlib.pyplot as plt
matplotlib.use('Agg')

from src.dnn.train_utils import exists

# 设置日志
logger = logging.getLogger(__name__)

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'SimHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

from src.co4icf.pipeline.schema import GLOBAL_SCALE

EV_TO_ERG = 1.602176634e-12   # erg / eV
AMU_TO_G  = 1.66053906660e-24 # g / amu
MION_G    = 2.5 * AMU_TO_G    # DT mean ion mass in g

class MSELossWithPhysics(nn.Module):
    """
    Physics Confine NN for training
    """
    def __init__(
        self, 
        config: DictConfig, 
        input_scalers=None,
        output_scalers=GLOBAL_SCALE
    ):
        super().__init__()
        self.config = config
        self.criterion: nn.Module = nn.MSELoss()
        self.input_scalers = input_scalers
        self.output_scalers = output_scalers


    def calculate_mass(self, layer_mass: torch.Tensor, output_boundary_index: torch.Tensor):
        """
        Calculate mass from layer_mass and boundary index in a differentiable way.

        单位: g
        """
        # layer_mass: (B, num_layers=160)
        B, num_layers = layer_mass.shape
        
        # 1. Pre-calculate cumulative mass (B, num_layers)
        # cumsum_mass[b, k] = sum(layer_mass[b, 0...k])
        # This represents mass of layers 0 to k (inclusive).
        cumsum_mass = torch.cumsum(layer_mass, dim=1)
        
        # 2. Pad with 0 at the beginning to handle index=0 case (mass=0)
        # padded_cumsum: (B, num_layers + 1)
        # index 0 -> 0
        # index 1 -> layer 0
        # index k -> layers 0 to k-1
        zeros = torch.zeros((B, 1), device=layer_mass.device, dtype=layer_mass.dtype)
        padded_cumsum = torch.cat([zeros, cumsum_mass], dim=1)
        
        # 3. Prepare indices
        # output_boundary_index: (B, T=160)
        # We need to gather from padded_cumsum using these indices.
        # Clamp indices to valid range [0, num_layers]
        # Note: num_layers is a valid index in padded_cumsum (total mass)
        idx = output_boundary_index.float().clamp(0, num_layers)
        
        # 4. Manual Linear Interpolation
        idx_floor = idx.floor().long().clamp(0, num_layers)
        idx_ceil = (idx_floor + 1).clamp(0, num_layers)
        
        # Calculate weight: fractional part
        weight = idx - idx_floor.float()
        
        # Gather values
        # padded_cumsum is (B, num_layers+1)
        # We need to gather along dim 1.
        # idx_floor/ceil are (B, T).
        mass_floor = torch.gather(padded_cumsum, 1, idx_floor)
        mass_ceil = torch.gather(padded_cumsum, 1, idx_ceil)
        
        # Interpolate
        mass = mass_floor * (1.0 - weight) + mass_ceil * weight
        
        return mass
    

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

        # parser outputs data
        step = 160
        # Indices in outputs:
        # 0: mass_avg_radius
        # 1: mass_avg_velocity
        # 2: mass_avg_temperature
        # 3: ablation_boundary (index)
        # 4: ablation_boundary_radius
        
        # Extract predictions
        output_rho_c = outputs[:, 0*step:1*step]            # ablation_mass_avg_density
        output_v_c = outputs[:, 1*step:2*step]              # ablation_mass_avg_velocity
        output_temp_ion = outputs[:, 2*step:3*step]         # ablation_mass_avg_temperature
        output_boundary_index = outputs[:, 3*step:4*step]   # ablation_boundary (index)
        output_x_boundary = outputs[:, 4*step:5*step]       # ablation_boundary_radius

        # JsonlDataset(return_all_columns=True) should already provide torch.Tensor fields.
        laser_waveform = batch_dict['laser_waveform']
        layer_mass = batch_dict['layer_mass']
        ablation_boundary = batch_dict['ablation_boundary']
        boundary_ion_temperature = batch_dict['boundary_ion_temperature']
        mass_avg_density = batch_dict['new_ablation_mass_avg_density']
        mass_avg_velocity = batch_dict['new_ablation_mass_avg_velocity']
        mass_avg_temperature = batch_dict['new_ablation_mass_avg_temperature']
        ablation_boundary_radius = batch_dict['new_ablation_boundary_radius']

        # Ensure physics tensors are float32 for numerical stability.
        laser_waveform = laser_waveform.to(dtype=phys_dtype)
        layer_mass = layer_mass.to(dtype=phys_dtype)
        ablation_boundary = ablation_boundary.to(dtype=phys_dtype)
        boundary_ion_temperature = boundary_ion_temperature.to(dtype=phys_dtype)
        mass_avg_density = mass_avg_density.to(dtype=phys_dtype)
        mass_avg_velocity = mass_avg_velocity.to(dtype=phys_dtype)
        mass_avg_temperature = mass_avg_temperature.to(dtype=phys_dtype)
        ablation_boundary_radius = ablation_boundary_radius.to(dtype=phys_dtype)

        # Apply Output Scalers to Targets for MSE calculation
        # We need to scale the targets to match the model's output scale
        if self.output_scalers is not None:
            # Scale the ground truth values
            gt_mass_avg_density = mass_avg_density / self.output_scalers.get('new_ablation_mass_avg_density', 1.0)
            gt_mass_avg_velocity = mass_avg_velocity / self.output_scalers.get('new_ablation_mass_avg_velocity', 1.0)
            gt_mass_avg_temperature = mass_avg_temperature / self.output_scalers.get('new_ablation_mass_avg_temperature', 1.0)
            gt_ablation_boundary = ablation_boundary / self.output_scalers.get('ablation_boundary', 1.0)
            gt_ablation_boundary_radius = ablation_boundary_radius / self.output_scalers.get('new_ablation_boundary_radius', 1.0)
        else:
            gt_mass_avg_density = mass_avg_density 
            gt_mass_avg_velocity = mass_avg_velocity
            gt_mass_avg_temperature = mass_avg_temperature
            gt_ablation_boundary = ablation_boundary
            gt_ablation_boundary_radius = ablation_boundary_radius

        # Construct target tensor for MSE Loss
        new_targets = [
            gt_mass_avg_density, 
            gt_mass_avg_velocity, 
            gt_mass_avg_temperature, 
            gt_ablation_boundary, 
            gt_ablation_boundary_radius
        ]

        if self.config.is_debug:
            for i, target in enumerate(new_targets):
                logger.info(f"Target {i} shape: {target.shape}")
                logger.info(f"Target {i} max: {target.max().item()}")
                logger.info(f"Target {i} min: {target.min().item()}")
                logger.info(f"Target {i} mean: {target.mean().item()}")
            logger.info(f"Targets shape: {torch.cat(new_targets, dim=1).shape}")
            
        new_targets = torch.cat(new_targets, dim=1).to(dtype=model_dtype)

        # 1. Standard MSE Loss (Scaled vs Scaled)
        loss_l2 = self.criterion(outputs, new_targets)
        loss_l2 = loss_l2.float()
        loss = loss_l2
        
        # 2. Physics Loss
        # Unscale predictions for Physics Loss
        phys_boundary_index = (output_boundary_index.float() * float(self.output_scalers.get('ablation_boundary', 1.0))).to(dtype=phys_dtype)
        phys_v_scale = float(self.output_scalers.get('new_ablation_mass_avg_velocity', 1.0))
        phys_v = (output_v_c.float() * phys_v_scale).to(dtype=phys_dtype)
        phys_radius = (output_x_boundary.float() * float(self.output_scalers.get('new_ablation_boundary_radius', 1.0))).to(dtype=phys_dtype) # TODO: 
        
        loss_m = torch.tensor(0.0, device=outputs.device, dtype=phys_dtype)
        loss_p = torch.tensor(0.0, device=outputs.device, dtype=phys_dtype)
        loss_E = torch.tensor(0.0, device=outputs.device, dtype=phys_dtype)
        
        if output_boundary_index is not None:
            lambda_m = self.config.optim.loss_lambdas.get('loss_m', 0.0)
            lambda_p = self.config.optim.loss_lambdas.get('loss_p', 0.0)
            lambda_E = self.config.optim.loss_lambdas.get('loss_E', 0.0)

            mass = self.calculate_mass(layer_mass, phys_boundary_index)
            dotm_A = self._m_grad_norm(laser_waveform)
            dotM_abl = dotm_A * 4 * torch.pi * (ablation_boundary_radius ** 2)
            dt = 0.05e-9

            mass_target_curve = torch.cumsum(dotM_abl, dim=1) * dt
            mass_init = layer_mass.sum(dim=1, keepdim=True)
            mass_limit = torch.clamp(mass_init - mass_target_curve, min=0.0)
            mass_violation = torch.relu(mass - mass_limit)
            loss_m = torch.mean(mass_violation ** 2)

            u_ex = 2 * torch.sqrt(torch.clamp(boundary_ion_temperature, min=0.0) * EV_TO_ERG / MION_G)
            p = -mass * phys_v
            p_confine = torch.cumsum(dotM_abl * u_ex, dim=1) * dt
            p_violation = torch.relu(p - p_confine)
            loss_p = torch.mean(p_violation ** 2)

            # TODO: ensure that 物理约束仅仅限于 ablation stage
            eps = torch.tensor(1e-12, device=outputs.device, dtype=phys_dtype)
            u_imp = torch.cumsum(u_ex * dotM_abl / (mass_limit + eps), dim=1) * dt
            energy = 0.5 * mass * (phys_v ** 2)
            energy_limit = 0.5 * mass_limit * (u_imp ** 2)
            energy_violation = torch.relu(energy - energy_limit)
            loss_E = torch.mean(energy_violation ** 2)

            loss = loss + float(lambda_m) * loss_m + float(lambda_p) * loss_p + float(lambda_E) * loss_E

        return loss.float(), loss_m.float(), loss_p.float(), loss_E.float(), loss_l2.float()
