"""
基于 denoising-diffusion-pytorch 库的 Diffusion 采样器
直接使用库提供的 Unet1D 和 GaussianDiffusion1D，不重复造轮子

作者: AI Assistant
日期: 2025-10-27
版本: 2.0
"""

from typing import Dict, Any, Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import os

# 从同一目录导入 DDPM 1D 实现
from src.sample.sampler.DDPM_1d import Unet1D, GaussianDiffusion1D, Dataset1D, Trainer1D
from src.sample.base import WaveformSampler
import logging  

logger = logging.getLogger(__name__)

class DiffusionSamplerV2(WaveformSampler):
    """
    基于 denoising-diffusion-pytorch 库的高性能 Diffusion 采样器
    
    双模型架构（与 PPCA/VAE 保持一致）：
    - 波形分支：处理 (N, 851) 激光波形数据
    - 靶丸分支：处理 (N, 3) 靶丸参数
    
    直接使用 denoising-diffusion-pytorch 库提供的组件
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        初始化 Diffusion 采样器
        
        Args:
            config: 配置字典，包含：
                - waveform_timesteps: 波形 diffusion 步数 (默认1000)
                - target_timesteps: 靶丸 diffusion 步数 (默认500)
                - waveform_dim: 波形模型维度 (默认64)
                - target_dim: 靶丸模型维度 (默认32)
                - epochs: 训练轮数 (默认2000)
                - batch_size: 批次大小 (默认32)
                - learning_rate: 学习率 (默认1e-4)
                - device: 设备 ('cuda' 或 'cpu')
        """
        super().__init__(config)
        
        # 默认配置
        default_config = {
            'waveform_timesteps': 1000,
            'target_timesteps': 500,
            'waveform_dim': 64,
            'target_dim': 32,
            'waveform_dim_mults': (1, 2, 4),
            'target_dim_mults': (1,),  # 靶丸数据只有3维，不进行下采样
            'epochs': 2000,
            'batch_size': 32,
            'learning_rate': 1e-4,
            'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        }
        
        # 合并配置
        for key, value in default_config.items():
            if key not in self.config:
                self.config[key] = value
        
        self.device = torch.device(self.config['device'])
        
        # GaussianDiffusion1D 模型（延迟到 fit 时创建）
        self.waveform_diffusion = None
        self.target_diffusion = None
        
        # 训练历史
        self.waveform_final_loss = None
        self.target_final_loss = None
        
        # 记录原始数据长度（用于padding/unpadding）
        self.original_waveform_len = None
        self.padded_waveform_len = None
        
        # 数据归一化参数（用于将数据缩放到[0,1]范围）
        self.waveform_min = None
        self.waveform_max = None
        self.target_min = None
        self.target_max = None
        
        # Checkpoint directories
        self.waveform_ckpt_dir = None
        self.target_ckpt_dir = None
    
    def _compute_padded_length(self, length: int, num_downsamples: int) -> int:
        """
        计算需要padding到的长度，使其能被2^num_downsamples整除
        
        Args:
            length: 原始长度
            num_downsamples: 下采样层数
        
        Returns:
            padded_length: padding后的长度
        """
        divisor = 2 ** num_downsamples
        if length % divisor == 0:
            return length
        return ((length // divisor) + 1) * divisor
    
    def fit(self, waveform_data: np.ndarray, target_data: np.ndarray) -> 'DiffusionSamplerV2':
        """
        拟合 Diffusion 模型
        
        Args:
            waveform_data: (N, D) 波形数据矩阵
            target_data: (N, 3) 靶丸参数矩阵
        
        Returns:
            self: 支持链式调用
        """
        logger.warning("\n开始训练 Diffusion 模型 (使用 denoising-diffusion-pytorch)...")
        logger.warning(f"设备: {self.device}")
        logger.warning(f"波形数据: {waveform_data.shape}")
        logger.warning(f"靶丸数据: {target_data.shape}")
        
        # === 0. 数据归一化：将数据缩放到[0,1]范围 ===
        # 记录原始数据范围（用于反归一化）
        self.waveform_min = waveform_data.min()
        self.waveform_max = waveform_data.max()
        self.target_min = target_data.min()
        self.target_max = target_data.max()
        
        logger.warning(f"\n数据归一化:")
        logger.warning(f"  波形范围: [{self.waveform_min:.4f}, {self.waveform_max:.4f}]")
        logger.warning(f"  靶丸范围: [{self.target_min:.4f}, {self.target_max:.4f}]")
        
        # 归一化到[0, 1]（为auto_normalize准备）
        waveform_data_normalized = (waveform_data - self.waveform_min) / (self.waveform_max - self.waveform_min + 1e-8)
        target_data_normalized = (target_data - self.target_min) / (self.target_max - self.target_min + 1e-8)
        
        logger.warning(f"  归一化后波形范围: [{waveform_data_normalized.min():.4f}, {waveform_data_normalized.max():.4f}]")
        logger.warning(f"  归一化后靶丸范围: [{target_data_normalized.min():.4f}, {target_data_normalized.max():.4f}]")
        
        # === 1. Padding波形到合适长度 ===
        self.original_waveform_len = waveform_data_normalized.shape[1]
        num_waveform_downsamples = len(self.config['waveform_dim_mults'])
        self.padded_waveform_len = self._compute_padded_length(
            self.original_waveform_len, 
            num_waveform_downsamples
        )
        
        if self.padded_waveform_len != self.original_waveform_len:
            logger.warning(f"\n波形Padding:")
            logger.warning(f"  原始长度 {self.original_waveform_len} 不能被 2^{num_waveform_downsamples} 整除")
            logger.warning(f"  将padding到 {self.padded_waveform_len} (末尾补零)")
            # Pad: (N, D) -> (N, D_padded)
            pad_width = ((0, 0), (0, self.padded_waveform_len - self.original_waveform_len))
            waveform_data_padded = np.pad(waveform_data_normalized, pad_width, mode='constant', constant_values=0)
        else:
            logger.warning(f"✓ 波形长度 {self.original_waveform_len} 可以被 2^{num_waveform_downsamples} 整除，无需padding")
            waveform_data_padded = waveform_data_normalized
        
        # === 1. 训练波形模型 ===
        logger.warning("\n[1/2] 训练波形 Diffusion 模型...")
        waveform_seq_len = waveform_data_padded.shape[1]
        logger.warning(f"  序列长度: {waveform_seq_len}")
        
        # 创建波形 Unet 模型
        # self_condition=True: 使用上一步预测作为额外条件，改善时间一致性
        waveform_model = Unet1D(
            dim=self.config['waveform_dim'],
            dim_mults=self.config['waveform_dim_mults'],
            channels=1,  # 单通道
            self_condition=True  # 启用自条件（重要：提升时间连续性）
        )
        
        # 创建 GaussianDiffusion1D（这是库提供的核心类）
        self.waveform_diffusion = GaussianDiffusion1D(
            waveform_model,
            seq_length=waveform_seq_len,
            timesteps=self.config['waveform_timesteps'],
            objective='pred_v',  # 改用 v-prediction（比 pred_noise 更稳定，尤其是长序列）
            auto_normalize=True,  # 让库自动处理归一化
            channel_first=True
        ).to(self.device)
        
        # 准备数据：(N, D_padded) -> (N, 1, D_padded) for channel_first
        waveform_tensor = torch.from_numpy(waveform_data_padded).float().unsqueeze(1)
        
        # 使用 Dataset1D（库提供的数据集类）
        waveform_dataset = Dataset1D(waveform_tensor)
        
        # 使用 Trainer1D 进行训练（支持多GPU自动并行）
        # 转换 epochs 为 training steps
        num_samples = waveform_tensor.shape[0]
        steps_per_epoch = max(1, num_samples // self.config['batch_size'])
        train_num_steps = steps_per_epoch * self.config['epochs']
        save_every = max(1, train_num_steps // 10)  # 保存10个检查点
        
        self.waveform_ckpt_dir = os.path.join('outputs', 'ckpt_of_diffusion', 'waveform')
        logger.warning(f"  训练步数: {train_num_steps} ({self.config['epochs']} epochs × {steps_per_epoch} steps/epoch)")
        logger.warning(f"  检查点保存: 每 {save_every} 步")
        
        waveform_trainer = Trainer1D(
            self.waveform_diffusion,
            dataset=waveform_dataset,
            train_batch_size=self.config['batch_size'],
            train_lr=self.config['learning_rate'],
            train_num_steps=train_num_steps,
            gradient_accumulate_every=1,
            ema_decay=0.995,
            save_and_sample_every=save_every,
            num_samples=4,  # 采样数量（用于验证）
            results_folder=self.waveform_ckpt_dir,
            amp=True,  # 混合精度训练
            mixed_precision_type='fp16'
        )
        
        # 训练
        waveform_trainer.train()
        
        # 训练完成后获取最终 loss（从最后的训练状态）
        self.waveform_final_loss = 0.0  # Trainer1D 不直接返回 loss，需要从日志获取
        logger.warning(f"✓ 波形模型训练完成!")
        logger.warning(f"  检查点已保存至: {self.waveform_ckpt_dir}")
        
        # === 2. 训练靶丸模型 ===
        logger.warning("\n[2/2] 训练靶丸 Diffusion 模型...")
        target_seq_len = target_data_normalized.shape[1]
        
        # 创建靶丸 Unet 模型
        target_model = Unet1D(
            dim=self.config['target_dim'],
            dim_mults=self.config['target_dim_mults'],
            channels=1
        )
        
        # 创建 GaussianDiffusion1D
        self.target_diffusion = GaussianDiffusion1D(
            target_model,
            seq_length=target_seq_len,
            timesteps=self.config['target_timesteps'],
            objective='pred_noise',
            auto_normalize=True,
            channel_first=True
        ).to(self.device)
        
        # 准备数据
        target_tensor = torch.from_numpy(target_data_normalized).float().unsqueeze(1)
        target_dataset = Dataset1D(target_tensor)
        
        # 使用 Trainer1D 进行训练（支持多GPU自动并行）
        # 转换 epochs 为 training steps
        num_samples = target_tensor.shape[0]
        steps_per_epoch = max(1, num_samples // self.config['batch_size'])
        train_num_steps = steps_per_epoch * self.config['epochs']
        save_every = max(1, train_num_steps // 10)  # 保存10个检查点
        
        self.target_ckpt_dir = os.path.join('outputs', 'ckpt_of_diffusion', 'target')
        logger.warning(f"  训练步数: {train_num_steps} ({self.config['epochs']} epochs × {steps_per_epoch} steps/epoch)")
        logger.warning(f"  检查点保存: 每 {save_every} 步")
        
        target_trainer = Trainer1D(
            self.target_diffusion,
            dataset=target_dataset,
            train_batch_size=self.config['batch_size'],
            train_lr=self.config['learning_rate'],
            train_num_steps=train_num_steps,
            gradient_accumulate_every=1,
            ema_decay=0.995,
            save_and_sample_every=save_every,
            num_samples=4,  # 采样数量（用于验证）
            results_folder=self.target_ckpt_dir,
            amp=True,  # 混合精度训练
            mixed_precision_type='fp16'
        )
        
        # 训练
        target_trainer.train()
        
        # 训练完成后获取最终 loss（从最后的训练状态）
        self.target_final_loss = 0.0  # Trainer1D 不直接返回 loss，需要从日志获取
        logger.warning(f"✓ 靶丸模型训练完成!")
        logger.warning(f"  检查点已保存至: {self.target_ckpt_dir}")
        
        self._is_fitted = True
        logger.warning("\n✓ Diffusion 模型训练完成!")
        return self
    
    def sample(self, n_samples: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        生成新样本
        
        Args:
            n_samples: 生成的样本数量
        
        Returns:
            tuple: (generated_waveforms, generated_targets)
                - generated_waveforms: (n_samples, D) 生成的波形数据
                - generated_targets: (n_samples, 3) 生成的靶丸参数
        """
        if not self.is_fitted:
            raise RuntimeError("模型未拟合，请先调用 fit() 方法")
        
        logger.warning(f"\n生成 {n_samples} 个样本...")
        
        self.waveform_diffusion.eval()
        self.target_diffusion.eval()
        
        with torch.no_grad():
            # 关键：使用库提供的 sample() 方法
            logger.warning("  从波形模型采样...")
            waveform_samples = self.waveform_diffusion.sample(batch_size=n_samples)
            # Shape: (n_samples, 1, D_padded) -> (n_samples, D_padded)
            waveform_samples = waveform_samples.squeeze(1).cpu().numpy()
            
            # Unpadding：去除padding部分，恢复到原始长度
            if self.original_waveform_len != self.padded_waveform_len:
                logger.warning(f"  去除padding: {self.padded_waveform_len} -> {self.original_waveform_len}")
                waveform_samples = waveform_samples[:, :self.original_waveform_len]
            
            logger.warning("  从靶丸模型采样...")
            target_samples = self.target_diffusion.sample(batch_size=n_samples)
            # Shape: (n_samples, 1, 3) -> (n_samples, 3)
            target_samples = target_samples.squeeze(1).cpu().numpy()
        
        # 反归一化：将 [0, 1] 范围恢复到原始数据范围
        logger.warning(f"\n反归一化:")
        logger.warning(f"  采样后波形范围: [{waveform_samples.min():.4f}, {waveform_samples.max():.4f}]")
        logger.warning(f"  采样后靶丸范围: [{target_samples.min():.4f}, {target_samples.max():.4f}]")
        
        waveform_samples = waveform_samples * (self.waveform_max - self.waveform_min) + self.waveform_min
        target_samples = target_samples * (self.target_max - self.target_min) + self.target_min
        
        logger.warning(f"  反归一化后波形范围: [{waveform_samples.min():.4f}, {waveform_samples.max():.4f}]")
        logger.warning(f"  反归一化后靶丸范围: [{target_samples.min():.4f}, {target_samples.max():.4f}]")
        
        logger.warning("✓ 采样完成!")
        return waveform_samples, target_samples
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        获取模型信息
        
        Returns:
            包含模型详细信息的字典
        """
        if not self.is_fitted:
            return {'status': 'not_fitted'}
        
        return {
            'sampler_type': 'DiffusionV2 (denoising-diffusion-pytorch)',
            'waveform_model': {
                'type': 'GaussianDiffusion1D',
                'seq_length': self.waveform_diffusion.seq_length,
                'original_length': self.original_waveform_len,
                'padded_length': self.padded_waveform_len,
                'timesteps': self.config['waveform_timesteps'],
                'unet_dim': self.config['waveform_dim'],
                'dim_mults': self.config['waveform_dim_mults'],
                'final_loss': self.waveform_final_loss,
                'training_epochs': self.config['epochs'],
                'auto_normalize': True
            },
            'target_model': {
                'type': 'GaussianDiffusion1D',
                'seq_length': self.target_diffusion.seq_length,
                'timesteps': self.config['target_timesteps'],
                'unet_dim': self.config['target_dim'],
                'dim_mults': self.config['target_dim_mults'],
                'final_loss': self.target_final_loss,
                'training_epochs': self.config['epochs'],
                'auto_normalize': True
            },
            'device': str(self.device),
            'batch_size': self.config['batch_size'],
            'learning_rate': self.config['learning_rate']
        }
    
    def evaluate_quality(self, original_waveforms: np.ndarray, original_targets: np.ndarray,
                        generated_waveforms: np.ndarray, generated_targets: np.ndarray) -> Dict[str, Any]:
        """
        评估生成样本质量
        
        Args:
            original_waveforms: 原始波形数据
            original_targets: 原始靶丸数据
            generated_waveforms: 生成的波形数据
            generated_targets: 生成的靶丸数据
        
        Returns:
            包含质量指标的字典
        """
        metrics = {}
        
        # 波形统计对比
        metrics['waveform_stats'] = {
            'original_mean': float(original_waveforms.mean()),
            'generated_mean': float(generated_waveforms.mean()),
            'original_std': float(original_waveforms.std()),
            'generated_std': float(generated_waveforms.std()),
            'original_min': float(original_waveforms.min()),
            'generated_min': float(generated_waveforms.min()),
            'original_max': float(original_waveforms.max()),
            'generated_max': float(generated_waveforms.max())
        }
        
        # 靶丸统计对比
        metrics['target_stats'] = {
            'original_mean': float(original_targets.mean()),
            'generated_mean': float(generated_targets.mean()),
            'original_std': float(original_targets.std()),
            'generated_std': float(generated_targets.std()),
            'original_min': float(original_targets.min()),
            'generated_min': float(generated_targets.min()),
            'original_max': float(original_targets.max()),
            'generated_max': float(generated_targets.max())
        }
        
        return metrics
