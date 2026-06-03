"""
采样质量评估工具
Sampling Quality Evaluation Tools

提供采样分布和原始分布在PCA空间的KL散度和余弦相似度计算
"""

import numpy as np
from sklearn.decomposition import PCA
import logging
from src.util.plot_sample import visualize_waveform_envelope
logger = logging.getLogger(__name__)


def compute_pca_kl_divergence(original_data, generated_data, n_components=8, epsilon=1e-8):
    """
    计算采样分布和原始分布经过PCA后的KL散度
    
    Args:
        original_data: (N_orig, D) 原始波形数据
        generated_data: (N_gen, D) 生成波形数据
        n_components: PCA降维后的维度
        epsilon: 用于数值稳定性的小常数
        
    Returns:
        dict: {
            'kl_divergence': float,  # KL散度值
            'pca_explained_variance': float,  # PCA解释方差比
            'n_components': int,  # 使用的主成分数量
        }
    """
    # 确保数据维度正确
    if original_data.ndim != 2 or generated_data.ndim != 2:
        raise ValueError("输入数据必须为二维 (N, D)")
    
    if original_data.shape[1] != generated_data.shape[1]:
        raise ValueError("原始数据和生成数据的特征维度必须相同")
    
    # 调整n_components不超过数据维度和样本数
    max_components = min(original_data.shape[1], 
                         original_data.shape[0] - 1,
                         generated_data.shape[0] - 1)
    n_components = min(n_components, max_components)
    
    logger.info(f"使用 {n_components} 个主成分进行KL散度计算")
    
    # 在原始数据上拟合PCA
    pca = PCA(n_components=n_components)
    pca.fit(original_data)
    
    # 投影到PCA空间
    orig_projected = pca.transform(original_data)
    gen_projected = pca.transform(generated_data)
    
    # 计算两个分布的均值和协方差
    orig_mean = np.mean(orig_projected, axis=0)
    gen_mean = np.mean(gen_projected, axis=0)
    
    orig_cov = np.cov(orig_projected.T) + epsilon * np.eye(n_components)
    gen_cov = np.cov(gen_projected.T) + epsilon * np.eye(n_components)
    
    # 计算KL散度: KL(P_orig || P_gen)
    # KL(N(μ1,Σ1) || N(μ2,Σ2)) = 0.5 * [tr(Σ2^-1 Σ1) + (μ2-μ1)^T Σ2^-1 (μ2-μ1) - k + ln(det(Σ2)/det(Σ1))]
    try:
        gen_cov_inv = np.linalg.inv(gen_cov)
        
        # 计算各项
        trace_term = np.trace(gen_cov_inv @ orig_cov)
        
        mean_diff = gen_mean - orig_mean
        mahalanobis_term = mean_diff.T @ gen_cov_inv @ mean_diff
        
        det_ratio = np.linalg.det(gen_cov) / np.linalg.det(orig_cov)
        log_det_term = np.log(det_ratio + epsilon)
        
        kl_divergence = 0.5 * (trace_term + mahalanobis_term - n_components + log_det_term)
        
    except np.linalg.LinAlgError:
        logger.warning("协方差矩阵奇异，使用近似方法计算KL散度")
        # 使用简化方法：基于直方图的KL散度估计
        kl_divergence = _histogram_kl_divergence(orig_projected, gen_projected)
    
    return {
        'kl_divergence': float(kl_divergence),
        'pca_explained_variance': float(np.sum(pca.explained_variance_ratio_)),
        'n_components': n_components,
        'orig_mean': orig_mean.tolist(),
        'gen_mean': gen_mean.tolist(),
    }


def _histogram_kl_divergence(data1, data2, bins=30):
    """使用直方图估计多维KL散度的近似值"""
    kl_sum = 0.0
    n_dims = data1.shape[1]
    
    for dim in range(n_dims):
        # 为每个维度计算直方图
        hist1, bin_edges = np.histogram(data1[:, dim], bins=bins, density=True)
        hist2, _ = np.histogram(data2[:, dim], bins=bin_edges, density=True)
        
        # 归一化并添加平滑项避免除零
        hist1 = hist1 + 1e-10
        hist2 = hist2 + 1e-10
        hist1 = hist1 / np.sum(hist1)
        hist2 = hist2 / np.sum(hist2)
        
        # 计算KL散度
        kl = np.sum(hist1 * np.log(hist1 / hist2))
        kl_sum += kl
    
    return kl_sum / n_dims  # 返回平均KL散度


def compute_pca_cosine_similarity(original_data, generated_data, n_components=8):
    """
    计算采样分布和原始分布经过PCA后的余弦相似度
    
    在PCA空间中，比较两个分布的主方向（均值向量）的余弦相似度
    
    Args:
        original_data: (N_orig, D) 原始波形数据
        generated_data: (N_gen, D) 生成波形数据
        n_components: PCA降维后的维度
        
    Returns:
        dict: {
            'cosine_similarity': float,  # 余弦相似度 [-1, 1]
            'mean_l2_distance': float,  # L2距离
            'pca_explained_variance': float,  # PCA解释方差比
            'n_components': int,  # 使用的主成分数量
        }
    """
    # 确保数据维度正确
    if original_data.ndim != 2 or generated_data.ndim != 2:
        raise ValueError("输入数据必须为二维 (N, D)")
    
    if original_data.shape[1] != generated_data.shape[1]:
        raise ValueError("原始数据和生成数据的特征维度必须相同")
    
    # 调整n_components不超过数据维度和样本数
    max_components = min(original_data.shape[1], 
                         original_data.shape[0] - 1,
                         generated_data.shape[0] - 1)
    n_components = min(n_components, max_components)
    
    logger.info(f"使用 {n_components} 个主成分进行余弦相似度计算")
    
    # 在原始数据上拟合PCA
    pca = PCA(n_components=n_components)
    pca.fit(original_data)
    
    # 投影到PCA空间
    orig_projected = pca.transform(original_data)
    gen_projected = pca.transform(generated_data)
    
    # 计算两个分布的均值向量
    orig_mean = np.mean(orig_projected, axis=0)
    gen_mean = np.mean(gen_projected, axis=0)
    
    # 计算余弦相似度
    cosine_sim = np.dot(orig_mean, gen_mean) / (np.linalg.norm(orig_mean) * np.linalg.norm(gen_mean) + 1e-10)
    
    # 计算L2距离作为补充指标
    l2_distance = np.linalg.norm(orig_mean - gen_mean)
    
    # 额外计算：分布形状的相似度（基于协方差矩阵的Frobenius范数）
    orig_cov = np.cov(orig_projected.T)
    gen_cov = np.cov(gen_projected.T)
    cov_frobenius_dist = np.linalg.norm(orig_cov - gen_cov, ord='fro')
    
    return {
        'cosine_similarity': float(cosine_sim),
        'mean_l2_distance': float(l2_distance),
        'covariance_frobenius_distance': float(cov_frobenius_dist),
        'pca_explained_variance': float(np.sum(pca.explained_variance_ratio_)),
        'n_components': n_components,
        'orig_mean_norm': float(np.linalg.norm(orig_mean)),
        'gen_mean_norm': float(np.linalg.norm(gen_mean)),
    }


def eval_quality_func(original_waveforms, generated_waveforms, n_components=8):
    """
    综合评估采样质量
    
    Args:
        original_waveforms: (N_orig, D) 原始波形数据
        generated_waveforms: (N_gen, D) 生成波形数据
        n_components: PCA降维后的维度
        
    Returns:
        dict: 包含KL散度和余弦相似度等指标的字典
    """
    logger.info("开始评估采样质量...")
    
    kl_metrics = compute_pca_kl_divergence(original_waveforms, generated_waveforms, n_components)
    cosine_metrics = compute_pca_cosine_similarity(original_waveforms, generated_waveforms, n_components)
    
    results = {
        'kl_divergence': kl_metrics,
        'cosine_similarity': cosine_metrics,
    }
    
    logger.info(f"KL散度: {kl_metrics['kl_divergence']:.6f}")
    logger.info(f"余弦相似度: {cosine_metrics['cosine_similarity']:.6f}")
    logger.info(f"均值L2距离: {cosine_metrics['mean_l2_distance']:.6f}")
    
    return results


def evaluate_sampling_quality():
    """
    评估采样质量：计算KL散度、余弦相似度，并生成包络线可视化
    
    从 combined_data.npz 中加载原始波形和生成波形，进行质量评估
    """
    import numpy as np
    import os
    from datetime import datetime
    
    try:
        import scripts.raw2real as e2i
    except ImportError as e:
        logger.error(f"无法导入exp2inp模块: {e}")
        return
    
    # 获取数据文件路径
    try:
        output_dir = e2i.CONFIG['output']['root']
        output_file = e2i.CONFIG['output']['output_npz_file']
        npz_file = os.path.join(output_dir, output_file)
    except Exception as e:
        logger.error(f"无法获取配置路径: {e}")
        return
    
    if not os.path.exists(npz_file):
        logger.warning(f"数据文件不存在: {npz_file}，跳过评估")
        return
    
    logger.warning("=" * 60)
    logger.warning("开始评估采样质量...")
    logger.warning("=" * 60)
    
    # 加载数据
    data = np.load(npz_file, allow_pickle=True)
    
    # 获取采样器类型
    sampler_type = data.get('sampler_type', 'unknown')
    if isinstance(sampler_type, (np.ndarray, np.generic)):
        sampler_type = sampler_type.item()
    

    if 'exp_data' not in data or 'generated_samples' not in data:
        logger.warning("数据文件中缺少 exp_data 或 generated_samples，跳过评估")
        data.close()
        return
    
    exp_data = data['exp_data']
    generated_samples = data['generated_samples']
    
    # 根据 2D+3 公式动态计算维度
    total_dim = exp_data.shape[1]
    D = (total_dim - 3) // 2
    logger.info(f"检测到数据维度: D={D}, 总维度={total_dim}")
    
    # 提取波形部分 [D:2*D]
    original_waveforms = exp_data[:, D:2*D]
    generated_waveforms = generated_samples[:, D:2*D]
    
    logger.info(f"原始波形数据: {original_waveforms.shape}")
    logger.info(f"生成波形数据: {generated_waveforms.shape}")
    
    # 1. 计算评估指标
    logger.warning("\n1. 计算PCA空间的KL散度和余弦相似度...")
    try:
        n_components = min(8, D, original_waveforms.shape[0] - 1, generated_waveforms.shape[0] - 1)
        eval_results = eval_quality_func(
            original_waveforms, 
            generated_waveforms, 
            n_components=n_components
        )
        
        logger.warning(f"\n评估结果:")
        logger.warning(f"  KL散度: {eval_results['kl_divergence']['kl_divergence']:.6f}")
        logger.warning(f"  余弦相似度: {eval_results['cosine_similarity']['cosine_similarity']:.6f}")
        logger.warning(f"  均值L2距离: {eval_results['cosine_similarity']['mean_l2_distance']:.6f}")
        logger.warning(f"  协方差Frobenius距离: {eval_results['cosine_similarity']['covariance_frobenius_distance']:.6f}")
        logger.warning(f"  PCA解释方差比: {eval_results['kl_divergence']['pca_explained_variance']:.4f}")
    except Exception as e:
        logger.error(f"评估指标计算失败: {e}")
        eval_results = None
    
    # 2. 生成包络线可视化
    logger.warning("\n2. 生成波形包络线可视化...")
    # 获取时间戳（从生成数据的时间戳或创建新的）
    timestamp = data.get('generation_timestamp', None)
    

    if timestamp:
        try:
  
  
            
            # 将numpy类型转换为Python原生类型
            if isinstance(timestamp, (np.ndarray, np.generic)):
                timestamp = timestamp.item()
            

            
            # 从 ISO 格式转换为文件名格式
            timestamp_obj = datetime.fromisoformat(timestamp)
            timestamp_str = timestamp_obj.strftime("%Y%m%d_%H%M%S")
            
        except (ValueError, AttributeError) as e:
            timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    else:
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    try:
        
        envelope_stats = visualize_waveform_envelope(
            generated_waveforms,
            n_show=100,
            timestamp=timestamp_str,
            sampler_type=sampler_type
        )
        
        logger.warning(f"  包络振幅范围: [{envelope_stats['min_amplitude']:.6f}, {envelope_stats['max_amplitude']:.6f}]")
        logger.warning(f"  平均振幅: {envelope_stats['mean_amplitude']:.6f}")
    except Exception as e:
        logger.error(f"包络线可视化失败: {e}")
        envelope_stats = None
    
    # 3. 保存评估结果
    if eval_results is not None or envelope_stats is not None:
        logger.warning("\n3. 保存评估结果...")
        try:
            # 创建评估结果目录
            eval_output_dir = os.path.join(output_dir, 'evaluation')
            os.makedirs(eval_output_dir, exist_ok=True)
            
            # 保存为npz文件
            save_dict = {}
            if eval_results is not None:
                save_dict['kl_divergence'] = eval_results['kl_divergence']
                save_dict['cosine_similarity'] = eval_results['cosine_similarity']
            if envelope_stats is not None:
                save_dict['envelope_stats'] = envelope_stats
            
            eval_file = os.path.join(eval_output_dir, f'evaluation_metrics_{timestamp_str}.npz')
            np.savez(eval_file, **save_dict)
            logger.warning(f"  评估结果已保存到: {eval_file}")
        except Exception as e:
            logger.error(f"保存评估结果失败: {e}")
    
    data.close()
    
    logger.warning("=" * 60)
    logger.warning("采样质量评估完成")
    logger.warning("=" * 60)




if __name__ == "__main__":
    """
    测试评估指标：从实际的 combined_data.npz 加载数据
    """
    import os
    
    logging.basicConfig(level=logging.INFO)
    
    # 尝试从实际数据文件加载
    try:
        import scripts.raw2real as e2i
        output_dir = e2i.CONFIG['output']['root']
        output_file = e2i.CONFIG['output']['output_npz_file']
        npz_file = os.path.join(output_dir, output_file)
        
        if os.path.exists(npz_file):
            logger.info(f"从文件加载数据: {npz_file}")
            data = np.load(npz_file, allow_pickle=True)
            
            if 'exp_data' in data and 'generated_samples' in data:
                exp_data = data['exp_data']
                generated_samples = data['generated_samples']
                
                # 解析维度
                total_dim = exp_data.shape[1]
                D = (total_dim - 3) // 2
                
                # 提取波形部分
                original_waveforms = exp_data[:, D:2*D]
                generated_waveforms = generated_samples[:, D:2*D]
                
                logger.info(f"数据维度: D={D}")
                logger.info(f"原始波形: {original_waveforms.shape}")
                logger.info(f"生成波形: {generated_waveforms.shape}")
                
                # 评估
                n_components = min(8, D, original_waveforms.shape[0] - 1, generated_waveforms.shape[0] - 1)
                results = eval_quality_func(original_waveforms, generated_waveforms, n_components)
                
                print("\n" + "=" * 60)
                print("评估结果（基于实际数据）:")
                print("=" * 60)
                print(f"KL散度: {results['kl_divergence']['kl_divergence']:.6f}")
                print(f"余弦相似度: {results['cosine_similarity']['cosine_similarity']:.6f}")
                print(f"均值L2距离: {results['cosine_similarity']['mean_l2_distance']:.6f}")
                print(f"协方差Frobenius距离: {results['cosine_similarity']['covariance_frobenius_distance']:.6f}")
                print(f"PCA解释方差比: {results['kl_divergence']['pca_explained_variance']:.4f}")
                print("=" * 60)
                
                data.close()
            else:
                raise ValueError("数据文件中缺少 exp_data 或 generated_samples")
        else:
            raise FileNotFoundError(f"数据文件不存在: {npz_file}")
            
    except Exception as e:
        logger.warning(f"无法从实际数据加载: {e}")
        logger.info("使用模拟数据进行测试...")
        
        # 生成测试数据（回退方案）
        np.random.seed(42)
        n_samples = 1000
        n_features = 100
        
        # 原始数据：从多元正态分布采样
        mean_orig = np.zeros(n_features)
        cov_orig = np.eye(n_features) * 0.5
        original = np.random.multivariate_normal(mean_orig, cov_orig, n_samples)
        
        # 生成数据：稍微不同的分布
        mean_gen = np.ones(n_features) * 0.1
        cov_gen = np.eye(n_features) * 0.6
        generated = np.random.multivariate_normal(mean_gen, cov_gen, n_samples)
        
        # 评估
        results = eval_quality_func(original, generated, n_components=8)
        
        print("\n" + "=" * 60)
        print("评估结果（基于模拟数据）:")
        print("=" * 60)
        print(f"KL散度: {results['kl_divergence']['kl_divergence']:.6f}")
        print(f"余弦相似度: {results['cosine_similarity']['cosine_similarity']:.6f}")
        print(f"均值L2距离: {results['cosine_similarity']['mean_l2_distance']:.6f}")
        print("=" * 60)

        
        