import os
import logging
import datetime

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
matplotlib.use('Agg')  # 设置为非交互式后端，避免Qt错误

import numpy as np
import h5py
from sklearn.decomposition import PCA

# 获取项目根目录（基于当前文件位置）
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))

logger = logging.getLogger(__name__)

# 创建带时间戳的plots目录（类似仿真输出）
def get_plots_dir(timestamp=None):
    """
    获取或创建带时间戳的plots目录
    
    Args:
        timestamp: 时间戳字符串，如果为None则自动生成
        
    Returns:
        str: plots目录路径
    """
    if timestamp is None:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    plots_dir = os.path.join(PROJECT_ROOT, 'outputs', 'plots', timestamp)
    os.makedirs(plots_dir, exist_ok=True)
    return plots_dir

def visualize_sampling_results(results_file=None, save_plots=True):
    """
    可视化PPCA采样结果
    
    Args:
        results_file: 包含生成结果的数据文件路径，如果为None则使用默认路径
        save_plots: 是否保存图片
    """
    if results_file is None:
        h5_default = os.path.join(PROJECT_ROOT, 'data', 'real', 'combined_samples.h5')
        npz_default = os.path.join(PROJECT_ROOT, 'data', 'real', 'combined_data.npz')
        results_file = h5_default if os.path.exists(h5_default) else npz_default
    
    # 使用带时间戳的目录
    plots_dir = get_plots_dir()
    
    logger.info("加载采样结果...")
    
    time_points = None

    if str(results_file).lower().endswith('.h5'):
        with h5py.File(results_file, 'r') as f:
            shots_grp = f['shots'] if 'shots' in f else f

            sampler_type = f.attrs.get('sampler_type', 'unknown')
            if isinstance(sampler_type, (np.ndarray, np.generic)):
                sampler_type = sampler_type.item()

            waveform_sigma2 = f.attrs.get('waveform_model_sigma2', None)
            target_sigma2 = f.attrs.get('target_model_sigma2', None)

            orig_waves = []
            orig_targets = []
            gen_waves = []
            gen_targets = []

            for k in shots_grp.keys():
                grp = shots_grp[k]
                if 'LPOWER' not in grp or 'TARGET' not in grp:
                    continue

                source = str(grp.attrs.get('source', ''))
                w = np.asarray(grp['LPOWER'][...], dtype=np.float32).reshape(-1)
                t = np.asarray(grp['TARGET'][...], dtype=np.float32).reshape(-1)

                if time_points is None and 'TIME' in grp:
                    time_points = np.asarray(grp['TIME'][...], dtype=np.float32).reshape(-1)

                if t.size < 3:
                    continue

                if source == 'generated':
                    gen_waves.append(w)
                    gen_targets.append(t[:3])
                else:
                    orig_waves.append(w)
                    orig_targets.append(t[:3])

        original_waveforms = np.asarray(orig_waves, dtype=np.float32)
        original_targets = np.asarray(orig_targets, dtype=np.float32)
        generated_waveforms = np.asarray(gen_waves, dtype=np.float32)
        generated_targets = np.asarray(gen_targets, dtype=np.float32)

        if original_waveforms.size == 0:
            raise ValueError(f"文件 {results_file} 中未找到原始样本数据（/shots/* 且非 generated）。")
        if generated_waveforms.size == 0:
            raise ValueError(f"文件 {results_file} 中未找到生成样本数据（/shots/* 且 attrs['source']=='generated'）。")

        D = int(original_waveforms.shape[1])
        original_sampling_data = np.hstack([original_waveforms, original_targets])
        generated_sampling_data = np.hstack([generated_waveforms, generated_targets])
    else:
        data = np.load(results_file)

        if 'generated_samples' not in data:
            raise ValueError(f"文件 {results_file} 中未找到生成的样本数据。请先运行 sampling.py 生成样本。")

        generated_samples = data['generated_samples']
        sampler_type = data.get('sampler_type', 'unknown')
        if isinstance(sampler_type, (np.ndarray, np.generic)):
            sampler_type = sampler_type.item()
        waveform_sigma2 = data.get('waveform_model_sigma2', None)
        target_sigma2 = data.get('target_model_sigma2', None)

        exp_data = data['exp_data']

        total_dim = exp_data.shape[1]
        D = (total_dim - 3) // 2
        logger.info(f"检测到数据维度: D={D}, 总维度={total_dim}")

        original_waveforms = exp_data[:, D:2*D]
        original_targets = exp_data[:, 2*D:2*D+3]
        original_sampling_data = np.hstack([original_waveforms, original_targets])

        generated_waveforms = generated_samples[:, D:2*D]
        generated_targets = generated_samples[:, 2*D:2*D+3]
        generated_sampling_data = np.hstack([generated_waveforms, generated_targets])
    
    # logger.info(f"最优潜在维度: {optimal_q}")
    logger.info(f"生成样本数量: {len(generated_samples)}")
    logger.info(f"原始样本数量: {len(original_sampling_data)}")
    
    # 创建图像
    fig = plt.figure(figsize=(20, 16))
    gs = GridSpec(4, 4, figure=fig, hspace=0.3, wspace=0.3)
    
    # (移除 BIC 曲线绘制 — 直接展示波形比较占据整行)
    
    # 2. 波形样本对比（选择前几个样本） — 占据第一行全部列
    ax2 = fig.add_subplot(gs[0, :])
    n_show_original = min(10000, len(original_waveforms))
    n_show_generated = min(0, len(generated_waveforms))
    if time_points is None:
        time_points = np.arange(D)  # 使用实际的波形维度 D
    
    # 原始波形
    for i in range(n_show_original):
        ax2.plot(time_points, original_waveforms[i], 'b-', alpha=0.7, linewidth=1)
    
    # 生成波形（随机选择几个）
    np.random.seed(42)
    random_indices = np.random.choice(len(generated_waveforms), n_show_generated, replace=False)
    for i in random_indices:
        ax2.plot(time_points, generated_waveforms[i], 'r--', alpha=0.7, linewidth=1)
    
    ax2.set_xlabel('Time Points')
    ax2.set_ylabel('Waveform Amplitude')
    ax2.set_title('Waveform Comparison (Blue solid=Original, Red dashed=Generated)')
    ax2.grid(True, alpha=0.3)
    
    # 3. 波形统计分布对比
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.hist(np.mean(original_waveforms, axis=1), bins=20, alpha=0.7, 
             label='Original', color='blue', density=True)
    n_gen_show = min(1000, len(generated_waveforms))
    ax3.hist(np.mean(generated_waveforms[:n_gen_show], axis=1), bins=20, alpha=0.7, 
             label='Generated', color='red', density=True)
    ax3.set_xlabel('Waveform Mean')
    ax3.set_ylabel('Density')
    ax3.set_title('Waveform Mean Distribution')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. 波形方差分布对比
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.hist(np.var(original_waveforms, axis=1), bins=20, alpha=0.7, 
             label='Original', color='blue', density=True)
    ax4.hist(np.var(generated_waveforms[:n_gen_show], axis=1), bins=20, alpha=0.7, 
             label='Generated', color='red', density=True)
    ax4.set_xlabel('Waveform Variance')
    ax4.set_ylabel('Density')
    ax4.set_title('Waveform Variance Distribution')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 5. 靶丸半径分布对比
    target_names = ['Radius1', 'Radius2', 'Radius3']
    for i in range(3):
        if i == 0:  # Radius1
            ax = fig.add_subplot(gs[1, 2])
        elif i == 1:  # Radius2
            ax = fig.add_subplot(gs[1, 3])
        else:  # Radius3
            ax = fig.add_subplot(gs[2, 0])
        
        ax.hist(original_targets[:, i], bins=15, alpha=0.7, 
                label='Original', color='blue', density=True)
        ax.hist(generated_targets[:n_gen_show, i], bins=15, alpha=0.7, 
                label='Generated', color='red', density=True)
        ax.set_xlabel(f'Target {target_names[i]}')
        ax.set_ylabel('Density')
        ax.set_title(f'{target_names[i]} Distribution')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # 6. 靶丸半径散点图对比（2D）
    ax6 = fig.add_subplot(gs[2, 1])
    ax6.scatter(original_targets[:, 0], original_targets[:, 1], 
                c='blue', alpha=0.8, s=50, label='Original')
    # 只显示部分生成样本以避免过密
    n_sample_show = min(200, len(generated_targets))
    sample_idx = np.random.choice(len(generated_targets), n_sample_show, replace=False)
    ax6.scatter(generated_targets[sample_idx, 0], generated_targets[sample_idx, 1], 
                c='red', alpha=0.6, s=30, label='Generated')
    ax6.set_xlabel('Target Radius 1')
    ax6.set_ylabel('Target Radius 2')
    ax6.set_title('Target Radius Correlation')
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    
    # 7. 主成分分析可视化
    ax7 = fig.add_subplot(gs[2, 2:])
    
    # 对原始和生成数据做PCA
    pca = PCA(n_components=2)
    
    # 合并数据进行PCA拟合
    all_data = np.vstack([original_sampling_data, generated_sampling_data[:n_gen_show]])
    pca.fit(all_data)
    
    # 投影
    orig_projected = pca.transform(original_sampling_data)
    gen_projected = pca.transform(generated_sampling_data[:n_gen_show])
    
    ax7.scatter(orig_projected[:, 0], orig_projected[:, 1], 
                c='blue', alpha=0.8, s=60, label='Original', edgecolor='black')
    ax7.scatter(gen_projected[:, 0], gen_projected[:, 1], 
                c='red', alpha=0.5, s=30, label='Generated')
    
    ax7.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
    ax7.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
    ax7.set_title('Principal Component Space Projection')
    ax7.legend()
    ax7.grid(True, alpha=0.3)
    
    # 8. 数据汇总表
    ax8 = fig.add_subplot(gs[3, :])
    ax8.axis('off')
    
    # 创建统计摘要
    summary_data = [
        ['Original Sample Count', f'{len(original_sampling_data)}'],
        ['Generated Sample Count', f'{len(generated_sampling_data)}'],
        ['Data Dimension', f'{original_sampling_data.shape[1]} ({D} waveform + 3 target)'],
        # ['Optimal Latent Dimension', f'{optimal_q}'],
        ['Waveform Model Noise Var', f'{waveform_sigma2:.2e}' if waveform_sigma2 is not None else 'N/A'],
        ['Target Model Noise Var', f'{target_sigma2:.2e}' if target_sigma2 is not None else 'N/A'],
        ['Waveform Mean Difference', f'{np.abs(np.mean(original_waveforms) - np.mean(generated_waveforms[:n_gen_show])):.6f}'],
        ['Target Mean Difference', f'{np.abs(np.mean(original_targets) - np.mean(generated_targets[:n_gen_show])):.6f}'],
        ['Generated Data Range', f'[{np.min(generated_sampling_data):.3f}, {np.max(generated_sampling_data):.3f}]']
    ]
    
    # 创建表格
    table = ax8.table(cellText=summary_data, 
                      colLabels=['Metric', 'Value'],
                      cellLoc='left',
                      loc='center',
                      colWidths=[0.4, 0.6])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2)
    
    # 设置表格样式
    for i in range(len(summary_data) + 1):
        for j in range(2):
            if i == 0:  # 标题行
                table[(i, j)].set_facecolor('#4CAF50')
                table[(i, j)].set_text_props(weight='bold', color='white')
            else:
                table[(i, j)].set_facecolor('#f0f0f0')
    
    # plt.suptitle('PPCA Sampling Results Visualization Analysis', fontsize=16, fontweight='bold')
    
    if save_plots:
        # 使用sampler_type作为文件名前缀
        save_path = os.path.join(plots_dir, f'{sampler_type}_sampling_analysis.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"可视化结果已保存到: {save_path}")
    
    # 关闭图形以释放内存
    plt.close(fig)
    
    # 打印数值摘要
    logger.warning(f"数值摘要:" 
                f"\n波形部分:" 
                f"\n  原始均值: {np.mean(original_waveforms):.6f}" 
                f"\n  生成均值: {np.mean(generated_waveforms[:n_gen_show]):.6f}" 
                f"\n  原始标准差: {np.std(original_waveforms):.6f}" 
                f"\n  生成标准差: {np.std(generated_waveforms[:n_gen_show]):.6f}" 
                f"\n靶丸半径部分:" 
                f"\n  半径1: 原始=[{np.min(original_targets[:, 0]):.6f}, {np.max(original_targets[:, 0]):.6f}], 生成=[{np.min(generated_targets[:n_gen_show, 0]):.6f}, {np.max(generated_targets[:n_gen_show, 0]):.6f}]" 
                f"\n  半径2: 原始=[{np.min(original_targets[:, 1]):.6f}, {np.max(original_targets[:, 1]):.6f}], 生成=[{np.min(generated_targets[:n_gen_show, 1]):.6f}, {np.max(generated_targets[:n_gen_show, 1]):.6f}]" 
                f"\n  半径3: 原始=[{np.min(original_targets[:, 2]):.6f}, {np.max(original_targets[:, 2]):.6f}], 生成=[{np.min(generated_targets[:n_gen_show, 2]):.6f}, {np.max(generated_targets[:n_gen_show, 2]):.6f}]")


def visualize_waveform_envelope(generated_waveforms, n_show=100, save_path=None, timestamp=None, sampler_type=''):
    """
    可视化生成波形的包络线和随机选择的100条曲线
    
    Args:
        generated_waveforms: (N, D) 生成的波形数据
        n_show: 显示的曲线数量（默认100）
        save_path: 保存路径，如果为None则自动生成
        timestamp: 时间戳字符串，用于自动生成保存路径
        sampler_type: 采样器类型（如'VAE', 'PPCA'），用于文件名前缀
    """
    if generated_waveforms.ndim != 2:
        raise ValueError("generated_waveforms 必须为二维 (N, D)")
    
    n_samples, D = generated_waveforms.shape
    n_show = min(n_show, n_samples)
    
    logger.info(f"生成波形包络线可视化，共{n_samples}个样本，显示{n_show}条曲线")
    
    # 计算包络线（最大值和最小值）
    envelope_max = np.max(generated_waveforms, axis=0)
    envelope_min = np.min(generated_waveforms, axis=0)
    envelope_mean = np.mean(generated_waveforms, axis=0)
    envelope_std = np.std(generated_waveforms, axis=0)
    
    # 随机选择n_show条曲线
    np.random.seed(42)
    random_indices = np.random.choice(n_samples, n_show, replace=False)
    selected_waveforms = generated_waveforms[random_indices]
    
    # 创建图像
    fig, axes = plt.subplots(2, 1, figsize=(16, 10))
    
    time_points = np.arange(D)
    
    # 子图1: 包络线 + 100条随机曲线
    ax1 = axes[0]
    
    # 绘制随机选择的曲线（半透明）
    for i in range(n_show):
        ax1.plot(time_points, selected_waveforms[i], 'gray', alpha=0.15, linewidth=0.5)
    
    # 绘制包络线
    ax1.fill_between(time_points, envelope_min, envelope_max, 
                      alpha=0.3, color='blue', label='Envelope (min-max)')
    ax1.plot(time_points, envelope_mean, 'r-', linewidth=2, label='Mean')
    ax1.plot(time_points, envelope_max, 'b--', linewidth=1.5, label='Max', alpha=0.7)
    ax1.plot(time_points, envelope_min, 'b--', linewidth=1.5, label='Min', alpha=0.7)
    
    ax1.set_xlabel('Time Points', fontsize=12)
    ax1.set_ylabel('Waveform Amplitude', fontsize=12)
    ax1.set_title(f'Generated Waveform Envelope with {n_show} Random Samples', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # 子图2: 包络线 + 均值±标准差带
    ax2 = axes[1]
    
    # 绘制均值±标准差带
    ax2.fill_between(time_points, envelope_mean - envelope_std, envelope_mean + envelope_std,
                      alpha=0.3, color='green', label='Mean ± Std')
    ax2.fill_between(time_points, envelope_min, envelope_max, 
                      alpha=0.2, color='blue', label='Envelope (min-max)')
    ax2.plot(time_points, envelope_mean, 'r-', linewidth=2, label='Mean')
    
    # 绘制几条代表性曲线（选择接近不同分位数的曲线）
    percentiles = [10, 25, 50, 75, 90]
    colors = ['purple', 'orange', 'green', 'cyan', 'magenta']
    
    for p, color in zip(percentiles, colors):
        # 找到最接近该分位数的曲线（基于均值）
        waveform_means = np.mean(generated_waveforms, axis=1)
        target_value = np.percentile(waveform_means, p)
        closest_idx = np.argmin(np.abs(waveform_means - target_value))
        ax2.plot(time_points, generated_waveforms[closest_idx], 
                color=color, linewidth=1, alpha=0.8, label=f'P{p}')
    
    ax2.set_xlabel('Time Points', fontsize=12)
    ax2.set_ylabel('Waveform Amplitude', fontsize=12)
    ax2.set_title('Waveform Envelope with Statistical Bands and Percentile Curves', fontsize=14, fontweight='bold')
    ax2.legend(loc='upper right', fontsize=10, ncol=2)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存图像
    if save_path is None:
        plots_dir = get_plots_dir(timestamp)
        # 添加sampler_type前缀
        filename_prefix = f"{sampler_type}_" if sampler_type else ""
        save_path = os.path.join(plots_dir, f'{filename_prefix}waveform_envelope_analysis.png')
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    logger.info(f"包络线可视化已保存到: {save_path}")
    
    # 关闭图形以释放内存
    plt.close(fig)
    
    # 返回统计信息
    stats = {
        'envelope_max': envelope_max,
        'envelope_min': envelope_min,
        'envelope_mean': envelope_mean,
        'envelope_std': envelope_std,
        'max_amplitude': float(np.max(envelope_max)),
        'min_amplitude': float(np.min(envelope_min)),
        'mean_amplitude': float(np.mean(envelope_mean)),
        'n_samples': n_samples,
        'n_shown': n_show,
    }
    
    return stats


if __name__ == "__main__":    
    visualize_sampling_results()
