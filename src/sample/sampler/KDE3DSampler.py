"""
3D 核密度估计（KDE）采样器
用于靶丸参数的同分布采样生成

作者: Assistant
日期: 2026-01-19
版本: 1.0
"""

from typing import Dict, Any, Tuple, Optional
import logging
import numpy as np
from scipy.stats import gaussian_kde

from src.sample.base import TargetSampler

logger = logging.getLogger(__name__)


class KDETargetSampler(TargetSampler):
    """3D KDE sampler for capsule (target) parameters.

    Preserves the joint distribution across all 3 target dimensions.
    Supports log-transform, quantile constraints, and rejection sampling.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)

        default_config = {
            'bandwidth_method': 'scott',
            'quantile_low': 1.0,
            'quantile_high': 99.0,
            'log_transform': False,
            'use_rejection_sampling': False,
            'rejection_max_attempts': 1000,
            'dtype': np.float32,
        }

        for key, value in default_config.items():
            if key not in self.config:
                self.config[key] = value

        # Legacy alias support
        if 'kde_bandwidth_method' in self.config and 'bandwidth_method' not in self.config:
            self.config['bandwidth_method'] = self.config.pop('kde_bandwidth_method')

        self._kde = None
        self._bounds_low = None
        self._bounds_high = None
        self._log_transformed = False

    def fit(self, target_data: np.ndarray) -> 'KDETargetSampler':
        """
        拟合靶丸参数的 3D KDE 模型
        
        Args:
            target_data: (N, 3) 靶丸参数数据
        
        Returns:
            self
        """
        if target_data.ndim != 2 or target_data.shape[1] != 3:
            raise ValueError(f"target_data 必须为二维 (N, 3)，当前形状: {target_data.shape}")
        
        logger.info(f"\n拟合靶丸参数 3D KDE 模型...")
        logger.info(f"  数据形状: {target_data.shape}")
        logger.info(f"  数据范围: [{target_data.min():.6f}, {target_data.max():.6f}]")
        
        # 1. 记录分位数边界
        q_low = self.config['quantile_low']
        q_high = self.config['quantile_high']
        self._bounds_low = np.percentile(target_data, q_low, axis=0)
        self._bounds_high = np.percentile(target_data, q_high, axis=0)
        
        logger.info(f"  分位数边界 ({q_low}%-{q_high}%):")
        for i in range(3):
            logger.info(f"    维度 {i}: [{self._bounds_low[i]:.6f}, {self._bounds_high[i]:.6f}]")
        
        # 2. 可选 log 变换
        if self.config['log_transform']:
            if np.any(target_data <= 0):
                logger.warning("  警告: 数据中有非正值，无法进行 log 变换，自动禁用")
                self.config['log_transform'] = False
                target_train = target_data
            else:
                logger.info("  应用 log 变换...")
                target_train = np.log(target_data)
                self._log_transformed = True
        else:
            target_train = target_data
        
        # 3. 拟合 3D KDE
        bw_method = self.config['bandwidth_method']
        logger.info(f"  拟合 3D KDE (bandwidth: {bw_method})...")
        
        # KDE 需要 (3, N) 转置
        self._kde = gaussian_kde(target_train.T, bw_method=bw_method)
        
        logger.info(f"✓ 靶丸参数 KDE 模型拟合完成")
        logger.info(f"  KDE 维度: {self._kde.d}")
        logger.info(f"  KDE 数据点数: {self._kde.n}")
        logger.info(f"  带宽因子: {self._kde.factor if hasattr(self._kde, 'factor') else 'N/A'}")
        
        self._is_fitted = True
        return self
    
    def sample(self, n_samples: int, **kwargs) -> np.ndarray:
        """
        生成靶丸参数样本
        
        Args:
            n_samples: 生成的样本数量
            **kwargs: 可选参数
                - apply_constraints: 是否应用边界约束 (默认: True)
        
        Returns:
            generated_targets: (n_samples, 3) 生成的靶丸参数
        """
        if not self.is_fitted or self._kde is None:
            raise RuntimeError("模型未拟合，请先调用 fit()")
        
        apply_constraints = kwargs.get('apply_constraints', True)
        use_rejection = self.config['use_rejection_sampling']
        
        logger.info(f"生成 {n_samples} 个靶丸参数样本...")
        logger.info(f"  约束模式: {'rejection' if use_rejection else 'clip'}")
        
        if use_rejection and apply_constraints:
            # Rejection sampling（严格边界）
            samples = self._sample_with_rejection(n_samples)
        else:
            # 直接采样 + clip（快速）
            samples = self._kde.resample(n_samples).T  # (n_samples, 3)
            
            # Exp 变换（如果训练时做了 log）
            if self._log_transformed:
                samples = np.exp(samples)
            
            # Clip 到分位数边界
            if apply_constraints:
                samples = np.clip(samples, self._bounds_low, self._bounds_high)
        
        logger.info(f"✓ 靶丸参数采样完成")
        logger.info(f"  生成形状: {samples.shape}")
        logger.info(f"  范围: [{samples.min():.6f}, {samples.max():.6f}]")
        for i in range(3):
            logger.info(f"    维度 {i}: [{samples[:, i].min():.6f}, {samples[:, i].max():.6f}]")
        
        return samples.astype(self.config['dtype'])
    
    def _sample_with_rejection(self, n_samples: int) -> np.ndarray:
        """
        使用 rejection sampling 生成满足边界约束的样本
        
        Args:
            n_samples: 目标样本数量
        
        Returns:
            samples: (n_samples, 3) 满足约束的样本
        """
        max_attempts = self.config['rejection_max_attempts']
        samples = []
        attempts = 0
        
        logger.info(f"  使用 rejection sampling（最大尝试: {max_attempts * n_samples}）...")
        
        while len(samples) < n_samples and attempts < max_attempts * n_samples:
            # 每次生成 2x 数量，提高效率
            batch_size = min(n_samples * 2, (n_samples - len(samples)) * 2)
            candidates = self._kde.resample(batch_size).T
            
            # Exp 变换
            if self._log_transformed:
                candidates = np.exp(candidates)
            
            # 筛选满足边界的样本
            mask = np.all(
                (candidates >= self._bounds_low) & 
                (candidates <= self._bounds_high),
                axis=1
            )
            valid = candidates[mask]
            samples.append(valid)
            attempts += batch_size
        
        samples = np.vstack(samples) if samples else np.empty((0, 3))
        samples = samples[:n_samples]
        
        if len(samples) < n_samples:
            logger.warning(f"  Rejection sampling 未能生成足够样本 ({len(samples)}/{n_samples})，"
                          f"剩余 {n_samples - len(samples)} 个用 clip 补齐")
            # 补齐不足的样本
            remaining = n_samples - len(samples)
            extra = self._kde.resample(remaining).T
            if self._log_transformed:
                extra = np.exp(extra)
            extra = np.clip(extra, self._bounds_low, self._bounds_high)
            samples = np.vstack([samples, extra]) if len(samples) > 0 else extra
        
        return samples
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        获取模型信息
        
        Returns:
            dict: 包含 KDE 模型配置和统计信息
        """
        if not self.is_fitted:
            raise RuntimeError("模型未拟合")
        
        return {
            'sampler_type': 'KDETargetSampler',
            'config': self.config,
            'kde_info': {
                'dimension': self._kde.d if self._kde else None,
                'n_samples': self._kde.n if self._kde else None,
                'bandwidth_method': self.config['bandwidth_method'],
                'log_transformed': self._log_transformed,
            },
            'bounds': {
                'low': self._bounds_low.tolist() if self._bounds_low is not None else None,
                'high': self._bounds_high.tolist() if self._bounds_high is not None else None,
            }
        }


# Backward-compatible alias
KDE3DSampler = KDETargetSampler

