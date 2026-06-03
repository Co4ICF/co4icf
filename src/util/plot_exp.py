import os
import logging
import datetime
from typing import Optional, List

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
matplotlib.use('Agg')  # 设置非交互式后端

from src import raw2real 

logger = logging.getLogger(__name__)

# 设置字体样式
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.style.use('default')  # 使用默认样式以避免兼容性问题

# 获取项目根目录（基于当前文件位置）
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..'))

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
    plots_dir = os.path.join(PROJECT_ROOT,'icf_ml_framework', 'outputs', 'plots', timestamp)
    os.makedirs(plots_dir, exist_ok=True)
    return plots_dir

# 默认使用当前时间戳（在模块加载时生成一次，同一次运行的所有图片保存到同一个目录）
PLOTS_DIR = get_plots_dir()


def plot_laser_power_comparison(shot_num: str, save_fig: bool = True):
    """
    绘制单发实验的激光功率对比图：原始数据vs清洗后数据
    
    Parameters:
    -----------
    shot_num : str
        发次编号
    save_fig : bool
        是否保存图片
    show_fig : bool
        是否显示图片
    """
    # 获取绘图数据
    plot_data = raw2real.process_lasershape_shot_for_plotting(shot_num)
    if plot_data is None:
        logger.error(f"发次 {shot_num} 数据获取失败")
        return
    
    # 创建图形和子图 - 使用4:3比例
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(f'Laser Power Time Series Comparison - Shot {shot_num}', fontsize=16, fontweight='bold')
    
    times = plot_data['times']
    
    # 定义颜色列表和通道标签 - 确保每个通道有唯一颜色
    if plot_data['raw_powers'].shape[1] <= 10:
        colors = plt.cm.tab10(np.linspace(0, 1, plot_data['raw_powers'].shape[1]))
    elif plot_data['raw_powers'].shape[1] <= 20:
        colors = plt.cm.tab20(np.linspace(0, 1, plot_data['raw_powers'].shape[1]))
    else:
        colors = plt.cm.hsv(np.linspace(0, 1, plot_data['raw_powers'].shape[1]))
    
    # 构建通道标签 (1down, 1up, 2down, 2up, ...)
    channel_labels = []
    for i in range(1, 9):
        channel_labels.extend([f'{i}down', f'{i}up'])
    
    # 读取设计波形数据并插值到当前时间点
    design_powers = raw2real.interpolate_design_curve_to_times(times)
    
    # 获取全局坐标轴范围以保持一致，包含设计波形
    all_powers_list = [plot_data['raw_powers'].flatten(), plot_data['clean_powers'].flatten()]
    if design_powers is not None:
        all_powers_list.append(design_powers)
    all_powers = np.concatenate(all_powers_list)
    y_min, y_max = np.min(all_powers) * 0.95, np.max(all_powers) * 1.05
    x_min, x_max = np.min(times), np.max(times)
    
    # 左图：原始数据
    ax1.set_title('Raw Data (All Channels)', fontsize=14)
    
    # 绘制每个通道，使用不同颜色和标签
    for i in range(plot_data['raw_powers'].shape[1]):
        color = colors[i]
        label = channel_labels[i] if i < len(channel_labels) else f'Ch{i+1}'
        ax1.plot(times, plot_data['raw_powers'][:, i], 
                color=color, alpha=0.7, linewidth=1.2, label=label)
    
    # 绘制设计波形
    if design_powers is not None:
        ax1.plot(times, design_powers, 
                color='blue', linewidth=3, label='Design Curve', alpha=0.8, linestyle='-')
    
    # 突出显示平均曲线
    ax1.plot(times, plot_data['raw_avg'], 
            color='black', linewidth=3, label='Average Power', alpha=0.9, linestyle='-')
    
    ax1.set_xlabel('Time (ns)', fontsize=12)
    ax1.set_ylabel('Power (TW)', fontsize=12)
    ax1.set_xlim(x_min, x_max)
    ax1.set_ylim(y_min, y_max)
    ax1.grid(True, alpha=0.3)
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9, ncol=1)
    
    # 右图：清洗后数据
    ax2.set_title(f'Cleaned Data (Removed {len(plot_data["removed_channels"])} Abnormal Channels)', fontsize=14)
    
    # 构建清洗后的通道标签（排除被移除的通道）
    clean_labels = []
    clean_color_indices = []
    for i, label in enumerate(channel_labels):
        if i not in plot_data['removed_channels']:
            clean_labels.append(label)
            clean_color_indices.append(i)
    
    # 绘制清洗后的通道，使用对应的颜色和标签
    for i, (color_idx, label) in enumerate(zip(clean_color_indices, clean_labels)):
        if i < plot_data['clean_powers'].shape[1]:
            color = colors[color_idx]
            ax2.plot(times, plot_data['clean_powers'][:, i], 
                    color=color, alpha=0.7, linewidth=1.2, label=label)
    
    # 绘制设计波形
    if design_powers is not None:
        ax2.plot(times, design_powers, 
                color='blue', linewidth=3, label='Design Curve', alpha=0.8, linestyle='-')
    
    # 先画原始平均线（作为参考，虚线）
    ax2.plot(times, plot_data['raw_avg'], 
            color='gray', linewidth=2.5, linestyle='-', 
            label='Raw Average', alpha=0.8)
    
    # 突出显示清洗后平均曲线
    ax2.plot(times, plot_data['clean_avg'], 
            color='red', linewidth=3, label='Cleaned Average', alpha=0.9, linestyle='-')
    
    ax2.set_xlabel('Time (ns)', fontsize=12)
    ax2.set_ylabel('Power (TW)', fontsize=12)
    ax2.set_xlim(x_min, x_max)
    ax2.set_ylim(y_min, y_max)
    ax2.grid(True, alpha=0.3)
    ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9, ncol=1)
    
    # 调整布局
    plt.tight_layout()
    
    # 添加信息文本
    removed_channels_str = ', '.join([channel_labels[i] if i < len(channel_labels) else f'Ch{i+1}' 
                                     for i in plot_data['removed_channels']])
    info_text = f"Total Channels: {plot_data['raw_powers'].shape[1]}, " \
                f"Kept: {plot_data['clean_powers'].shape[1]}, " \
                f"Removed: {removed_channels_str if removed_channels_str else 'None'}"
    fig.text(0.5, 0.02, info_text, ha='center', fontsize=10, style='italic')
    
    if save_fig:
        filepath = os.path.join(PLOTS_DIR, f'laser_power_comparison_{shot_num}.png')
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        logger.info(f"Saved figure: {filepath}")

    # Close figure to free resources in non-interactive environments
    plt.close(fig)
    return fig


def plot_multiple_shots_comparison(shot_list: Optional[List[str]] = None, max_shots: int = 5):
    """
    一次性绘制多发实验的激光功率对比图
    
    Parameters:
    -----------
    shot_list : List[str], optional
        发次列表，如果为None则自动获取前max_shots个可用发次
    max_shots : int
        最大绘制发次数
    """
    if shot_list is None:
        # 获取可用发次
        usable_shots, _ = raw2real.get_usable_shots()
        if not usable_shots:
            logger.error("没有找到可用的发次数据")
            return
        shot_list = usable_shots[:max_shots]
    
    logger.info(f"准备绘制发次: {shot_list}")
    
    # 为每个发次创建对比图
    for shot_num in shot_list:
        logger.info(f"正在处理发次 {shot_num}...")
        try:
            plot_laser_power_comparison(shot_num, save_fig=True)
        except Exception as e:
            logger.error(f"发次 {shot_num} 绘图失败: {e}")
    
    logger.info("所有图片绘制完成")


def analyze_average_power_trends(shot_list: Optional[List[str]] = None, max_shots: int = 10):
    """
    分析多发实验的平均功率趋势
    
    Parameters:
    -----------
    shot_list : List[str], optional
        发次列表
    max_shots : int
        最大分析发次数
    """
    if shot_list is None:
        usable_shots, _ = raw2real.get_usable_shots()
        if not usable_shots:
            logger.error("没有找到可用的发次数据")
            return
        shot_list = usable_shots[:max_shots]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Multi-Shot Average Power Trend Analysis', fontsize=16, fontweight='bold')
    
    raw_peaks = []
    clean_peaks = []
    shot_names = []
    
    # 定义颜色循环 - 使用更多颜色确保唯一性
    if len(shot_list) <= 10:
        colors = plt.cm.tab10(np.linspace(0, 1, len(shot_list)))
    elif len(shot_list) <= 20:
        colors = plt.cm.tab20(np.linspace(0, 1, len(shot_list)))
    else:
        # 对于更多发次，使用hsv色彩空间生成均匀分布的颜色
        colors = plt.cm.hsv(np.linspace(0, 1, len(shot_list)))
    
    # 收集数据以计算总体平均线
    all_raw_data = []
    all_clean_data = []
    all_times = []
    
    # 收集数据
    first_times = None  # 用于设计波形插值的参考时间
    for i, shot_num in enumerate(shot_list):
        plot_data = raw2real.process_lasershape_shot_for_plotting(shot_num)
        if plot_data is None:
            continue
            
        times = plot_data['times']
        if first_times is None:
            first_times = times  # 保存第一个成功读取的时间数组用于设计波形插值
        color = colors[i % len(colors)]
        
        # 绘制每发的平均功率曲线，始终显示图例
        ax1.plot(times, plot_data['raw_avg'], alpha=0.7, linewidth=1.8, 
                color=color, label=f'{shot_num}')
        ax2.plot(times, plot_data['clean_avg'], alpha=0.7, linewidth=1.8,
                color=color, label=f'{shot_num}')
        
        # 记录峰值功率
        raw_peaks.append(np.max(plot_data['raw_avg']))
        clean_peaks.append(np.max(plot_data['clean_avg']))
        shot_names.append(shot_num)
        
        # 收集数据用于计算总体平均线
        all_times.append(times)
        all_raw_data.append(plot_data['raw_avg'])
        all_clean_data.append(plot_data['clean_avg'])
    
    # 绘制设计波形（如果有数据的话）
    if first_times is not None:
        design_powers = raw2real.interpolate_design_curve_to_times(first_times)
        if design_powers is not None:
            ax1.plot(first_times, design_powers, 
                    color='blue', linewidth=3, label='Design Curve', alpha=0.8, linestyle='-')
            ax2.plot(first_times, design_powers, 
                    color='blue', linewidth=3, label='Design Curve', alpha=0.8, linestyle='-')
    
    # 计算并绘制总体平均线
    if len(all_raw_data) >= 2:  # 需要至少2条曲线才能计算交集
        # 找到时间范围的交集
        t_min = max(times[0] for times in all_times)  # 最晚的起始时间
        t_max = min(times[-1] for times in all_times)  # 最早的结束时间
        
        if t_max > t_min:  # 确保有有效的交集
            # 创建统一的时间网格（使用所有数据中最细的分辨率）
            min_dt = min(np.min(np.diff(times)) for times in all_times)
            common_times = np.arange(t_min, t_max + min_dt, min_dt)
            
            # 对每个发次的数据进行插值到统一时间网格
            interpolated_raw = []
            interpolated_clean = []
            
            for times, raw_avg, clean_avg in zip(all_times, all_raw_data, all_clean_data):
                # 只使用交集范围内的数据进行插值
                mask = (times >= t_min) & (times <= t_max)
                if np.sum(mask) >= 2:  # 确保有足够的点进行插值
                    raw_interp = np.interp(common_times, times[mask], raw_avg[mask])
                    clean_interp = np.interp(common_times, times[mask], clean_avg[mask])
                    interpolated_raw.append(raw_interp)
                    interpolated_clean.append(clean_interp)
            
            if len(interpolated_raw) >= 2:
                # 计算平均线
                overall_raw_avg = np.mean(interpolated_raw, axis=0)
                overall_clean_avg = np.mean(interpolated_clean, axis=0)
                
                # 绘制总体平均线
                ax1.plot(common_times, overall_raw_avg, color='black', linewidth=3.0, 
                        alpha=0.9, label='Overall Average', linestyle='-')
                ax2.plot(common_times, overall_clean_avg, color='black', linewidth=3.0,
                        alpha=0.9, label='Overall Average', linestyle='-')
                
                logger.info(f"总体平均线计算基于 {len(interpolated_raw)} 发次的数据")
                logger.info(f"时间交集范围: {t_min:.2f} ~ {t_max:.2f} ns")
            else:
                logger.warning("没有足够的有效数据用于计算总体平均线")
        else:
            logger.warning("各发次数据的时间范围没有交集，无法计算总体平均线")
    
    # 设置图形
    ax1.set_title('Raw Data Average Power', fontsize=14)
    ax1.set_xlabel('Time (ns)', fontsize=12)
    ax1.set_ylabel('Power (TW)', fontsize=12)
    ax1.grid(True, alpha=0.3)
    
    ax2.set_title('Cleaned Data Average Power', fontsize=14)
    ax2.set_xlabel('Time (ns)', fontsize=12)
    ax2.set_ylabel('Power (TW)', fontsize=12)
    ax2.grid(True, alpha=0.3)
    
    # 确保两个子图的纵坐标范围相同
    # 获取两个子图当前的y轴范围
    y1_min, y1_max = ax1.get_ylim()
    y2_min, y2_max = ax2.get_ylim()
    
    # 计算统一的y轴范围
    global_y_min = min(y1_min, y2_min)
    global_y_max = max(y1_max, y2_max)
    
    # 添加一些边距以确保数据完全可见
    y_margin = (global_y_max - global_y_min) * 0.05
    global_y_min -= y_margin
    global_y_max += y_margin
    
    # 应用统一的y轴范围到两个子图
    ax1.set_ylim(global_y_min, global_y_max)
    ax2.set_ylim(global_y_min, global_y_max)
    
    # 动态调整图例列数，使其在图外显示。由于两张子图共享图例，只需要展示右图的图例
    num_shots = len(shot_list)
    if num_shots > 0:
        # 每列大约30个条目
        ncol = (num_shots + 29) // 30
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8, ncol=ncol)
    
    plt.tight_layout()
    
    # 显示统计信息
    if raw_peaks and clean_peaks:
        logger.warning(f"峰值功率统计 ({len(shot_names)}发实验):" 
                       f"\n原始数据 - 平均: {np.mean(raw_peaks):.2f} TW, 标准差: {np.std(raw_peaks):.2f} TW" 
                       f"\n清洗数据 - 平均: {np.mean(clean_peaks):.2f} TW, 标准差: {np.std(clean_peaks):.2f} TW"
                       f"\n清洗效果: 峰值功率变化 {np.mean(clean_peaks) - np.mean(raw_peaks):+.2f} TW")
    
    filepath = os.path.join(PLOTS_DIR, 'laser_power_trends_analysis.png')
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    logger.info(f"Saved figure: {filepath}")
    plt.close(fig)
    
    return fig


def analyze_timing_statistics(shot_list: Optional[List[str]] = None, max_shots: int = 10):
    """
    分析多发实验的时间统计信息：开始时刻、结束时刻、持续时间
    
    Parameters:
    -----------
    shot_list : List[str], optional
        发次列表
    max_shots : int
        最大分析发次数
    save_stats : bool
        是否保存统计结果到文件
    """
    if shot_list is None:
        usable_shots, _ = raw2real.get_usable_shots()
        if not usable_shots:
            logger.warning("没有找到可用的发次数据")
            return
        shot_list = usable_shots[:max_shots]
    
    logger.info(f"正在分析 {len(shot_list)} 发实验的时间统计信息...")
    
    # 收集所有发次的时间数据
    start_times = []
    end_times = []
    durations = []
    shot_names = []
    
    for shot_num in shot_list:
        plot_data = raw2real.process_lasershape_shot_for_plotting(shot_num)
        if plot_data is None:
            logger.warning(f"发次 {shot_num} 数据获取失败，跳过")
            continue
        
        times = plot_data['times']
        start_time = np.min(times)
        end_time = np.max(times)
        duration = end_time - start_time
        
        start_times.append(start_time)
        end_times.append(end_time)
        durations.append(duration)
        shot_names.append(shot_num)
    
    if not start_times:
        logger.error("没有获取到有效的时间数据")
        return
    
    # 转换为numpy数组便于计算
    start_times = np.array(start_times)
    end_times = np.array(end_times)
    durations = np.array(durations)
    
    # 计算统计量
    stats = {
        'shot_count': len(shot_names),
        'shot_names': shot_names,
        'start_times': {
            'min': float(np.min(start_times)),
            'max': float(np.max(start_times)),
            'mean': float(np.mean(start_times)),
            'std': float(np.std(start_times))
        },
        'end_times': {
            'min': float(np.min(end_times)),
            'max': float(np.max(end_times)),
            'mean': float(np.mean(end_times)),
            'std': float(np.std(end_times))
        },
        'durations': {
            'min': float(np.min(durations)),
            'max': float(np.max(durations)),
            'mean': float(np.mean(durations)),
            'std': float(np.std(durations))
        }
    }
    
    logger.info(f"\n📊 开始时刻统计 (ns):"
                f"\n最小值: {stats['start_times']['min']:>8.2f}"
                f"\n最大值: {stats['start_times']['max']:>8.2f}"
                f"\n平均值: {stats['start_times']['mean']:>8.2f}"
                f"\n标准差: {stats['start_times']['std']:>8.2f}")
    
    logger.info(f"\n📊 结束时刻统计 (ns):"
                f"\n最小值: {stats['end_times']['min']:>8.2f}"
                f"\n最大值: {stats['end_times']['max']:>8.2f}"
                f"\n平均值: {stats['end_times']['mean']:>8.2f}"
                f"\n标准差: {stats['end_times']['std']:>8.2f}")
    
    logger.info(f"\n📊 持续时间统计 (ns):"
                f"\n最小值: {stats['durations']['min']:>8.2f}"
                f"\n最大值: {stats['durations']['max']:>8.2f}"
                f"\n平均值: {stats['durations']['mean']:>8.2f}"
                f"\n标准差: {stats['durations']['std']:>8.2f}")
    
    return stats


def analyze_target_distribution(shot_list: Optional[List[str]] = None, max_shots: int = 50):
    """
    统计Target数据三个维度的分布情况
    
    Parameters:
    -----------
    shot_list : List[str], optional
        发次列表，如果为None则自动获取前max_shots个可用发次
    max_shots : int
        最大分析发次数
    
    Returns:
    --------
    dict : 包含统计信息的字典
    """
    if shot_list is None:
        usable_shots, _ = raw2real.get_usable_shots()
        if not usable_shots:
            logger.error("没有找到可用的发次数据")
            return None
        shot_list = usable_shots[:max_shots]
    
    logger.info(f"正在分析 {len(shot_list)} 发实验的Target数据分布...")
    
    # 收集所有发次的Target数据
    all_target_data = []
    valid_shots = []
    
    for shot_num in shot_list:
        target_data = raw2real.process_target_shot(shot_num)
        if target_data is not None:
            all_target_data.append(target_data)
            valid_shots.append(shot_num)
        else:
            logger.warning(f"发次 {shot_num} Target数据获取失败，跳过")
    
    if not all_target_data:
        logger.error("没有获取到有效的Target数据")
        return None
    
    # 转换为numpy数组
    target_array = np.array(all_target_data)  # shape: (n_shots, 3)
    
    # 定义三个维度的名称
    dimension_names = ['Calculated Value', 'CD Average', 'CHCL Average']
    dimension_units = ['cm', 'cm', 'cm']
    
    # 计算统计信息
    stats = {
        'shot_count': len(valid_shots),
        'valid_shots': valid_shots,
        'dimensions': {}
    }
    
    for i, (name, unit) in enumerate(zip(dimension_names, dimension_units)):
        data = target_array[:, i]
        
        dim_stats = {
            'name': name,
            'unit': unit,
            'min': float(np.min(data)),
            'max': float(np.max(data)),
            'mean': float(np.mean(data)),
            'median': float(np.median(data)),
            'std': float(np.std(data)),
            'q25': float(np.percentile(data, 25)),
            'q75': float(np.percentile(data, 75)),
            'range': float(np.max(data) - np.min(data)),
            'cv': float(np.std(data) / np.mean(data)) if np.mean(data) != 0 else 0.0  # 变异系数
        }
        
        stats['dimensions'][f'dim_{i}'] = dim_stats
        
        # 打印统计信息
        logger.info(f"\n📈 {name} ({unit}):"
                    f"\n  最小值:   {dim_stats['min']:>12.6f}"
                    f"\n  最大值:   {dim_stats['max']:>12.6f}"
                    f"\n  平均值:   {dim_stats['mean']:>12.6f}"
                    f"\n  中位数:   {dim_stats['median']:>12.6f}"
                    f"\n  标准差:   {dim_stats['std']:>12.6f}"
                    f"\n  25分位:   {dim_stats['q25']:>12.6f}"
                    f"\n  75分位:   {dim_stats['q75']:>12.6f}"
                    f"\n  范围:     {dim_stats['range']:>12.6f}"
                    f"\n  变异系数: {dim_stats['cv']:>12.4f}")
    
    # 绘制分布图
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Target Data Distribution Analysis', fontsize=16, fontweight='bold')
    
    for i, (name, unit) in enumerate(zip(dimension_names, dimension_units)):
        data = target_array[:, i]
        
        # 直方图
        ax_hist = axes[0, i]
        ax_hist.hist(data, bins=20, alpha=0.7, color=plt.cm.Set1(i), edgecolor='black')
        ax_hist.set_title(f'{name} Distribution', fontsize=12)
        ax_hist.set_xlabel(f'{name} ({unit})', fontsize=10)
        ax_hist.set_ylabel('Frequency', fontsize=10)
        ax_hist.grid(True, alpha=0.3)
        
        # 添加统计线
        mean_val = np.mean(data)
        median_val = np.median(data)
        ax_hist.axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_val:.4f}')
        ax_hist.axvline(median_val, color='blue', linestyle='--', linewidth=2, label=f'Median: {median_val:.4f}')
        ax_hist.legend()
        
        # 箱线图
        ax_box = axes[1, i]
        # 使用 tick_labels 替代已弃用的 labels 参数 (Matplotlib 3.9 -> 3.11 兼容性)
        box_plot = ax_box.boxplot(data, patch_artist=True, tick_labels=[name])
        box_plot['boxes'][0].set_facecolor(plt.cm.Set1(i))
        box_plot['boxes'][0].set_alpha(0.7)
        ax_box.set_title(f'{name} Box Plot', fontsize=12)
        ax_box.set_ylabel(f'{name} ({unit})', fontsize=10)
        ax_box.grid(True, alpha=0.3)
        
        # 添加统计信息文本
        stats_text = f'μ={mean_val:.4f}\nσ={np.std(data):.4f}\nN={len(data)}'
        ax_box.text(0.02, 0.98, stats_text, transform=ax_box.transAxes, 
                   verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    
    # 保存图片
    filepath = os.path.join(PLOTS_DIR, 'target_distribution_analysis.png')
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    logger.info(f"\n图片已保存: {filepath}")
    plt.close(fig)
    
    return stats


def quick_plot(shot_num: str = None):
    """
    快速绘制单发实验对比图的便捷函数
    
    Parameters:
    -----------
    shot_num : str, optional
        发次编号，如果为None则自动选择第一个可用发次
    """
    if shot_num is None:
        usable_shots, _ = raw2real.get_usable_shots()
        if not usable_shots:
            logger.warning("没有找到可用的发次数据")
            return
        shot_num = usable_shots[0]
        logger.info(f"自动选择发次: {shot_num}")
    
    plot_laser_power_comparison(shot_num, save_fig=True)


def plot_exp():
    """
    主绘图函数，执行一系列示例绘图和分析任务
    """
    logger.info("=" * 50)
    logger.warning("激光惯性约束聚变实验数据可视化程序")
    logger.info("=" * 50)
    
    # 获取可用发次
    usable_shots, _ = raw2real.get_usable_shots()
    if not usable_shots:
        logger.error("没有找到可用的发次数据")
        exit(1)
    
    logger.info(f"找到 {len(usable_shots)} 个可用发次")
    # print(f"前5个发次: {usable_shots[:5]}")
    
    # 示例1: 绘制单发对比图
    plot_laser_power_comparison(usable_shots[0])
    
    # 示例2: 绘制多发趋势分析
    analyze_average_power_trends(usable_shots)
    
    # 示例3: 时间统计分析
    # analyze_timing_statistics(usable_shots)
    
    # 示例4: Target数据分布统计
    # analyze_target_distribution(usable_shots)
    
    logger.warning(f"所有分析完成！图片和统计结果已保存至 {PLOTS_DIR}/ 文件夹")


if __name__ == "__main__":
    # quick_plot('20250620100')
    plot_exp()
