"""
概率性主成分分析(PPCA)采样器实现
Probabilistic Principal Component Analysis Sampler Implementation

该模块实现了基于PPCA的数据采样器，用于激光惯性约束聚变实验数据的生成。

作者: Yuhan Wang
日期: 2025-09-30
版本: 2.0
"""

import logging
import numpy as np
from numpy.linalg import svd, eigh
import math
import warnings
from typing import Dict, Any, Tuple, Optional

from src.sample.base import WaveformSampler

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


logger = logging.getLogger(__name__)

Q_WAVEFORM = 8    # 波形潜在维度
Q_TARGET = 2      # 靶丸半径潜在维度


class PPCASampler(WaveformSampler):
    """
    基于概率性主成分分析(PPCA)的数据采样器
    
    该采样器使用双模型架构：
    1. 波形模型：对波形数据进行PPCA建模
    2. 靶丸模型：对靶丸半径数据进行PPCA建模
    
    PPCA模型：x = W*z + μ + ε
    其中: z ~ N(0, I_q), ε ~ N(0, σ²I_D)
    使用 Tipping & Bishop 的闭式最大似然估计方法
    
    配置参数：
        waveform_q: 波形数据的潜在维度 (默认: 8)
        target_q: 靶丸半径数据的潜在维度 (默认: 2)
        random_seed: 随机种子 (默认: 42)
        batch_size: 采样批处理大小 (默认: 20000)
        dtype: 数据类型 (默认: np.float32)
    
    使用示例：
    ```python
    from Sampler import reconstruct_samples
    
    config = {
        'waveform_q': 8,
        'target_q': 2,
        'random_seed': 42
    }
    sampler = PPCASampler(config)
    sampler.fit(waveform_data, target_data)
    new_waveforms, new_targets = sampler.sample(100)
    
    # 重构完整样本（如果需要）
    full_samples = reconstruct_samples(time_intervals_template, 
                                     new_waveforms, new_targets)
    ```
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        
        # 设置默认配置
        default_config = {
            'waveform_q': Q_WAVEFORM,
            'target_q': Q_TARGET,
            'random_seed': 42,
            'batch_size': 20000,
            'dtype': np.float32
        }
        
        for key, value in default_config.items():
            if key not in self.config:
                self.config[key] = value
        
        # 初始化波形模型参数
        self.waveform_mu = None
        self.waveform_W = None
        self.waveform_sigma2 = None
        self.waveform_eigvals = None
        self.waveform_eigvecs = None
        
        # 初始化靶丸模型参数
        self.target_mu = None
        self.target_W = None
        self.target_sigma2 = None
        self.target_eigvals = None
        self.target_eigvecs = None
        
        # 设置随机种子
        np.random.seed(self.config['random_seed'])
    
    # def fit(self, waveform_data: np.ndarray, target_data: np.ndarray) -> 'PPCASampler':
    #     """
    #     拟合双PPCA模型
        
    #     Args:
    #         waveform_data: (N, D) 波形数据矩阵
    #         target_data: (N, 3) 靶丸半径数据矩阵
            
    #     Returns:
    #         self: 拟合后的采样器实例
    #     """
        
    #     # 记录训练数据范围（用于约束生成样本）
    #     self.waveform_range = {
    #         'min': np.percentile(waveform_data, 1, axis=0),   # 1%分位数
    #         'max': np.percentile(waveform_data, 99, axis=0),  # 99%分位数
    #         'mean': np.mean(waveform_data, axis=0),
    #         'std': np.std(waveform_data, axis=0)
    #     }
        
    #     self.target_range = {
    #         'min': np.percentile(target_data, 1, axis=0),
    #         'max': np.percentile(target_data, 99, axis=0),
    #         'mean': np.mean(target_data, axis=0),
    #         'std': np.std(target_data, axis=0)
    #     }
        
    #     logger.warning(f"开始拟合PPCA双模型..."
    #                 f"\n波形模型：潜在维度 q={self.config['waveform_q']}"
    #                 f"\n靶丸模型：潜在维度 q={self.config['target_q']}"
    #                 f"\n波形数据范围: [{np.min(self.waveform_range['min']):.2e}, {np.max(self.waveform_range['max']):.2e}]"
    #                 f"\n靶丸数据范围: [{np.min(self.target_range['min']):.6f}, {np.max(self.target_range['max']):.6f}]")
        
    #     # 拟合波形模型
    #     self._fit_ppca_model(
    #         waveform_data, 
    #         self.config['waveform_q'],
    #         model_type='waveform'
    #     )
        
    #     # 拟合靶丸模型
    #     self._fit_ppca_model(
    #         target_data,
    #         self.config['target_q'],
    #         model_type='target'
    #     )
        
    #     # 计算模型信息（用于统计和诊断）
    #     self.model_info = {
    #         'waveform': {
    #             'q': self.config['waveform_q'],
    #             'sigma2': float(self.waveform_sigma2),
    #             'explained_variance_ratio': float(np.sum(
    #                 self.waveform_eigvals[:self.config['waveform_q']] / 
    #                 np.sum(self.waveform_eigvals)
    #             ))
    #         },
    #         'target': {
    #             'q': self.config['target_q'],
    #             'sigma2': float(self.target_sigma2),
    #             'explained_variance_ratio': float(np.sum(
    #                 self.target_eigvals[:self.config['target_q']] / 
    #                 np.sum(self.target_eigvals)
    #             ))
    #         }
    #     }
        
    #     self._is_fitted = True
        
    #     logger.info(f"模型拟合完成:" 
    #                 f"\n  波形模型: σ²={self.model_info['waveform']['sigma2']:.2e}, " 
    #                 f"解释方差={self.model_info['waveform']['explained_variance_ratio']:.3f}" 
    #                 f"\n  靶丸模型: σ²={self.model_info['target']['sigma2']:.2e}, " 
    #                 f"解释方差={self.model_info['target']['explained_variance_ratio']:.3f}")
        
    #     return self
    
    def fit(self, waveform_data: np.ndarray) -> 'PPCASampler':
        """
        拟合PPCA模型
        
        Args:
            waveform_data: (N, D) 波形数据矩阵
            
        Returns:
            self: 拟合后的采样器实例
        """
        
        # 记录训练数据范围（用于约束生成样本）
        self.waveform_range = {
            'min': np.percentile(waveform_data, 1, axis=0),   # 1%分位数
            'max': np.percentile(waveform_data, 99, axis=0),  # 99%分位数
            'mean': np.mean(waveform_data, axis=0),
            'std': np.std(waveform_data, axis=0)
        }
        
        logger.warning(f"开始拟合PPCA模型..."
                    f"\n波形模型：潜在维度 q={self.config['waveform_q']}"
                    f"\n波形数据范围: [{np.min(self.waveform_range['min']):.2e}, {np.max(self.waveform_range['max']):.2e}]")
        
        # 拟合波形模型
        self._fit_ppca_model(
            waveform_data, 
            self.config['waveform_q'],
            model_type='waveform'
        )
        
        # 计算模型信息（用于统计和诊断）
        self.model_info = {
            'waveform': {
                'q': self.config['waveform_q'],
                'sigma2': float(self.waveform_sigma2),
                'explained_variance_ratio': float(np.sum(
                    self.waveform_eigvals[:self.config['waveform_q']] / 
                    np.sum(self.waveform_eigvals)
                ))
            }
        }
        
        self._is_fitted = True
        
        logger.info(f"模型拟合完成:" 
                    f"\n  波形模型: σ²={self.model_info['waveform']['sigma2']:.2e}, " 
                    f"解释方差={self.model_info['waveform']['explained_variance_ratio']:.3f}" )
        
        return self
   
    def _fit_ppca_model(self, X: np.ndarray, q: int, model_type: str) -> None:
        """
        拟合单个PPCA模型（内部方法）
        
        Args:
            X: (N, D) 输入数据
            q: 潜在维度
            model_type: 'waveform' 或 'target'
        """
        N, D = X.shape
        if q >= D:
            raise ValueError(f"潜在维度 q={q} 必须小于数据维度 D={D}")
        
        # 计算均值并中心化
        mu = X.mean(axis=0)
        Y = X - mu
        
        # 使用SVD进行特征分解（数值稳定）
        U, s, Vt = svd(Y, full_matrices=False)
        
        # 计算样本协方差的特征值：eigenvalues = s^2 / N
        eigvals = (s**2) / N
        eigvecs = Vt.T  # 列向量是特征向量
        
        # 如果 N < D，补齐特征值和特征向量
        r = eigvals.size
        if r < D:
            eigvals_full = np.zeros(D)
            eigvals_full[:r] = eigvals
            eigvecs_full = np.zeros((D, D))
            eigvecs_full[:, :r] = eigvecs
            eigvals = eigvals_full
            eigvecs = eigvecs_full
        
        # 按降序排序
        idx = np.argsort(eigvals)[::-1]
        eigvals = eigvals[idx]
        eigvecs = eigvecs[:, idx]
        
        # 估计噪声方差 σ²
        if D - q > 0:
            sigma2 = np.mean(eigvals[q:])
        else:
            sigma2 = 1e-12
        
        # 设置σ²的数值稳定下界
        total_variance = np.sum(eigvals)
        relative_min_sigma2 = total_variance * 1e-6
        absolute_min_sigma2 = 1e-10
        min_sigma2 = max(relative_min_sigma2, absolute_min_sigma2)
        
        sigma2 = max(sigma2, min_sigma2)
        
        if sigma2 <= min_sigma2 * 1.1:
            logger.warning(f"{model_type}模型 σ²接近数值下界 ({sigma2:.2e} ≈ {min_sigma2:.2e})")
            logger.warning(f"建议考虑降低了q值或检查数据质量")
        
        # 构建载荷矩阵 W = U_q * (Λ_q - σ²I)^{1/2}
        Lambda_q = eigvals[:q]
        diff = Lambda_q - sigma2
        
        if np.any(diff <= 0):
            min_diff = np.min(diff)
            warnings.warn(f"{model_type}模型: 某些 (λ_i - σ²) <= 0，最小值: {min_diff:.2e}。潜在维度 q={q} 可能过大")
            diff = np.maximum(diff, 1e-12)
        
        Lroot = np.diag(np.sqrt(diff))
        U_q = eigvecs[:, :q]
        W = U_q.dot(Lroot)
        
        # 保存模型参数到对应的模型变量
        if model_type == 'waveform':
            self.waveform_mu = mu
            self.waveform_W = W
            self.waveform_sigma2 = sigma2
            self.waveform_eigvals = eigvals
            self.waveform_eigvecs = eigvecs
        elif model_type == 'target':
            self.target_mu = mu
            self.target_W = W
            self.target_sigma2 = sigma2
            self.target_eigvals = eigvals
            self.target_eigvecs = eigvecs
        else:
            raise ValueError(f"未知的模型类型: {model_type}")
    
    def sample(self, n_samples: int, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
        """
        生成新样本
        
        Args:
            n_samples: 生成的样本数量
            **kwargs: 可选参数
                - apply_waveform_constraints: 是否对波形应用非负约束 (默认: True)
                - apply_target_constraints: 是否对靶丸应用约束 (默认: False)
                - apply_range_constraints: 是否应用范围约束 (默认: True)
                - range_margin: 允许超出训练范围的比例 (默认: 0.2, 即20%)
                
        Returns:
            tuple: (generated_waveforms, generated_targets)
        """
        if not self.is_fitted:
            raise RuntimeError("模型未拟合，请先调用 fit() 方法")
        
        apply_waveform_constraints = kwargs.get('apply_waveform_constraints', True)
        # apply_target_constraints = kwargs.get('apply_target_constraints', False)
        apply_range_constraints = kwargs.get('apply_range_constraints', True)
        range_margin = kwargs.get('range_margin', 0.2)
        
        logger.info(f"生成 {n_samples} 个新样本...")
        
        # 生成波形样本
        logger.info(f"  生成波形样本（约束: {apply_waveform_constraints}）...")
        generated_waveforms = self._sample_from_ppca(
            n_samples,
            self.waveform_mu,
            self.waveform_W,
            self.waveform_sigma2,
            apply_waveform_constraints,
            data_range=self.waveform_range if apply_range_constraints else None,
            range_margin=range_margin
        )
        
        # 生成靶丸半径样本
        # logger.info(f"  生成靶丸半径样本（约束: {apply_target_constraints}）...")
        # generated_targets = self._sample_from_ppca(
        #     n_samples,
        #     self.target_mu,
        #     self.target_W,
        #     self.target_sigma2,
        #     apply_target_constraints,
        #     data_range=self.target_range if apply_range_constraints else None,
        #     range_margin=range_margin
        # )
        
        logger.info(f"生成完成！")
        logger.info(f"  波形数据形状: {generated_waveforms.shape}")
        # logger.info(f"  靶丸半径数据形状: {generated_targets.shape}")
        
        return generated_waveforms
    
    def _sample_from_ppca(self, n_samples: int, mu: np.ndarray, 
                         W: np.ndarray, sigma2: float,
                         apply_constraints: bool,
                         data_range: Optional[Dict] = None,
                         range_margin: float = 0.2) -> np.ndarray:
        """
        从PPCA模型生成样本（内部方法）
        
        Args:
            n_samples: 样本数量
            mu: 均值向量
            W: 载荷矩阵
            sigma2: 噪声方差
            apply_constraints: 是否应用非负约束
            data_range: 训练数据范围字典（包含'min'和'max'）
            range_margin: 允许超出训练范围的比例
        """
        D, q = W.shape
        batch_size = self.config['batch_size']
        dtype = self.config['dtype']
        
        samples = np.empty((n_samples, D), dtype=dtype)
        generated = 0
        clipped_count = 0
        
        while generated < n_samples:
            b = min(batch_size, n_samples - generated)
            
            # 生成潜在变量 z ~ N(0, I)
            Z = np.random.randn(b, q).astype(dtype)
            
            # 生成噪声 ε ~ N(0, σ²I)
            eps = np.random.randn(b, D).astype(dtype) * math.sqrt(sigma2)
            
            # x = μ + Wz + ε
            Xb = Z.dot(W.T) + mu + eps
            
            # 应用非负约束
            if apply_constraints:
                Xb = np.maximum(Xb, 0.0)
            
            # 应用范围约束
            if data_range is not None:
                lower_bound = data_range['min'] * (1 - range_margin)
                upper_bound = data_range['max'] * (1 + range_margin)
                
                # 统计被裁剪的值
                clipped_count += np.sum((Xb < lower_bound) | (Xb > upper_bound))
                
                # 裁剪到范围内
                Xb = np.clip(Xb, lower_bound, upper_bound)
            
            samples[generated:generated+b] = Xb
            generated += b
        
        # 报告裁剪统计
        if data_range is not None and clipped_count > 0:
            total_values = n_samples * D
            clip_ratio = clipped_count / total_values
            logger.info(f"    范围约束: {clipped_count}/{total_values} 个值被裁剪 ({clip_ratio*100:.2f}%)")
        
        return samples
    
    # ============================================================================
    # 可选的便利方法
    # ============================================================================
    
    def get_model_info(self) -> Dict[str, Any]:
        """获取模型信息和统计数据"""
        if not self.is_fitted:
            raise RuntimeError("模型未拟合")
            
        return {
            'config': self.config,
            'model_info': self.model_info,
            'sampler_type': 'PPCASampler'
        }
    
    def evaluate_quality(self, original_waveforms: np.ndarray, 
                        generated_waveforms: np.ndarray,
                        original_targets: np.ndarray, 
                        generated_targets: np.ndarray) -> Dict[str, Any]:
        """评估生成样本的质量"""
        return sample_quality_diagnostics(
            original_waveforms, generated_waveforms,
            original_targets, generated_targets
        )


# ============================================================================
# 质量诊断工具函数
# ============================================================================

def sample_quality_diagnostics(original_waveforms, generated_waveforms, 
                               original_targets, generated_targets):
    """
    诊断生成样本的质量（分别诊断波形和target）
    
    Args:
        original_waveforms: (N_orig, D) 原始波形数据
        generated_waveforms: (N_gen, D) 生成波形数据
        original_targets: (N_orig, 3) 原始靶丸半径数据
        generated_targets: (N_gen, 3) 生成靶丸半径数据
        
    Returns:
        dict: 诊断结果
    """
    logger.info("=== 采样质量诊断 ===")
    
    results = {'waveform': {}, 'target': {}}
    
    # 1. 波形诊断
    logger.info("--- 波形质量诊断 ---")
    waveform_results = _diagnose_single_component(original_waveforms, generated_waveforms, "波形")
    results['waveform'] = waveform_results
    
    # 2. 波形非负性检查
    negative_count = np.sum(generated_waveforms < 0)
    total_waveform_values = generated_waveforms.size
    negative_ratio = negative_count / total_waveform_values
    
    logger.info(f"波形非负性检查:" 
                f"\n  负值数量: {negative_count}" 
                f"\n  总波形值数量: {total_waveform_values}" 
                f"\n  负值比例: {negative_ratio:.6f} ({negative_ratio*100:.4f}%)" 
                f"\n  最小波形值: {np.min(generated_waveforms):.6f}")
    
    results['waveform']['negativity'] = {
        'negative_count': int(negative_count),
        'total_values': int(total_waveform_values),
        'negative_ratio': float(negative_ratio),
        'min_waveform_value': float(np.min(generated_waveforms))
    }
    
    # 3. 靶丸半径诊断
    logger.info("--- 靶丸半径质量诊断 ---")
    target_results = _diagnose_single_component(original_targets, generated_targets, "靶丸半径")
    results['target'] = target_results
    
    return results


def _diagnose_single_component(original_data, generated_data, component_name):
    """
    诊断单个数据组件的质量
    
    Args:
        original_data: (N_orig, D) 原始数据
        generated_data: (N_gen, D) 生成数据
        component_name: 组件名称
        
    Returns:
        dict: 诊断结果
    """
    results = {}
    
    # 1. 均值比较
    orig_mean = np.mean(original_data, axis=0)
    gen_mean = np.mean(generated_data, axis=0)
    mean_diff = np.abs(orig_mean - gen_mean)
    
    logger.info(f"{component_name}均值差异:" 
                f"\n  最大绝对差异: {np.max(mean_diff):.6f}" 
                f"\n  平均绝对差异: {np.mean(mean_diff):.6f}" 
                f"\n  相对差异 (RMS): {np.sqrt(np.mean((mean_diff / (np.abs(orig_mean) + 1e-8))**2)):.6f}")
    
    results['mean_difference'] = {
        'max_abs_diff': np.max(mean_diff),
        'mean_abs_diff': np.mean(mean_diff),
        'rms_relative_diff': np.sqrt(np.mean((mean_diff / (np.abs(orig_mean) + 1e-8))**2))
    }
    
    # 2. 方差比较
    orig_var = np.var(original_data, axis=0)
    gen_var = np.var(generated_data, axis=0)
    var_ratio = gen_var / (orig_var + 1e-8)
    
    logger.info(f"{component_name}方差比较 (生成/原始):" 
                f"\n  方差比例范围: [{np.min(var_ratio):.3f}, {np.max(var_ratio):.3f}]" 
                f"\n  方差比例均值: {np.mean(var_ratio):.3f}")
    
    results['variance_ratio'] = {
        'min_ratio': np.min(var_ratio),
        'max_ratio': np.max(var_ratio),
        'mean_ratio': np.mean(var_ratio)
    }
    
    # 3. 协方差矩阵比较（主成分）
    orig_cov = np.cov(original_data.T)
    gen_cov = np.cov(generated_data.T)
    
    orig_eigvals, _ = eigh(orig_cov)
    gen_eigvals, _ = eigh(gen_cov)
    
    # 按降序排序
    orig_idx = np.argsort(orig_eigvals)[::-1]
    gen_idx = np.argsort(gen_eigvals)[::-1]
    
    orig_eigvals = orig_eigvals[orig_idx]
    gen_eigvals = gen_eigvals[gen_idx]
    
    # 比较前几个主特征值
    n_compare = min(10, len(orig_eigvals))
    eigval_ratio = gen_eigvals[:n_compare] / (orig_eigvals[:n_compare] + 1e-8)
    
    logger.info(f"{component_name}主特征值比较 (前{n_compare}个):" 
                f"\n  特征值比例范围: [{np.min(eigval_ratio):.3f}, {np.max(eigval_ratio):.3f}]")
    
    results['eigenvalue_comparison'] = {
        'eigenvalue_ratios': eigval_ratio,
        'n_compared': n_compare
    }
    
    # 4. 分布统计
    logger.info(f"{component_name}分布统计:" 
                f"\n  原始数据范围: [{np.min(original_data):.6f}, {np.max(original_data):.6f}]" 
                f"\n  生成数据范围: [{np.min(generated_data):.6f}, {np.max(generated_data):.6f}]")
    
    results['range_comparison'] = {
        'original_range': [np.min(original_data), np.max(original_data)],
        'generated_range': [np.min(generated_data), np.max(generated_data)]
    }
    
    return results
