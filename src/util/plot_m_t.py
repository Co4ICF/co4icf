"""
绘制不同空间点的质量相关量随时间的变化
计算 m_i(t) = R_i(t) * 4π * x_i(t)^2
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.fort10_reader import Fort10Reader, Fort10Database


def load_data_from_source(data_source, shot_name=None):
    """
    从数据源加载物理量数据
    
    Args:
        data_source: fort.10 文件路径或 HDF5 数据库路径
        shot_name: 如果是数据库，需要指定 shot 名称
        
    Returns:
        physical_quantities: 物理量字典
    """
    if data_source.endswith('.h5') or data_source.endswith('.hdf5'):
        # 从 HDF5 数据库读取
        if shot_name is None:
            # 列出所有可用的 shots
            db = Fort10Database(data_source)
            shots = db.list_shots()
            if not shots:
                raise ValueError(f"数据库中没有可用的 shot 数据")
            print(f"可用的 shots: {len(shots)}")
            shot_name = shots[1]  # 使用第一个
            print(f"自动选择 shot: {shot_name}")
        
        db = Fort10Database(data_source)
        shot_data = db.get_shot_data(shot_name)
        physical_quantities = shot_data['physical_quantities']
        
        # 转换格式以匹配 Fort10Reader 的输出格式
        for qty_name, qty_data in physical_quantities.items():
            if 'attrs' in qty_data:
                attrs = qty_data['attrs']
                qty_data['type'] = attrs.get('type', 'unknown')
                qty_data['unit'] = attrs.get('unit', 'N/A')
                qty_data['description'] = attrs.get('description', 'N/A')
                qty_data['shape'] = qty_data['data'].shape
    else:
        # 从 fort.10 文件读取
        reader = Fort10Reader(data_source)
        reader.read_and_parse()
        reader.extract_physical_quantities()
        physical_quantities = reader.physical_quantities
    
    return physical_quantities


def compute_mass_quantity(physical_quantities):
    """
    计算质量相关量 m_i(t) = R_i(t) * 4π * x_i(t)^2 * dx
    
    Args:
        physical_quantities: 物理量字典
        
    Returns:
        m_it: (空间点数, 时间步数) 的数组
        time: 时间数组
        xc: 位置数组
    """
    # 提取物理量
    R = physical_quantities['R']['data']      # 密度 (g/cc)
    XC = physical_quantities['XC']['data']    # 位置坐标 (cm)
    X = physical_quantities['X']['data']      # 位置 (cm)
    TIME = physical_quantities['TIME']['data'].flatten()  # 时间 (s)
    
    # X 是界面位置 (n+1 个点), XC 是中心位置 (n 个点)
    # 需要匹配维度，使用 X[:-1] 来对应 XC
    # 或者使用网格宽度 dx = X[1:] - X[:-1]
    dx = X[1:, :] - X[:-1, :]  # 网格宽度
    
    # 计算 m_i(t) = R_i(t) * 4π * x_i(t)^2 * dx
    m_it = R * 4 * np.pi * XC**2 * dx  # 单位: g/cc * cm^3 = g/cm^2
    
    return m_it, TIME, XC


def plot_mass_time_curves(data_source, selected_indices=None, save_path=None, shot_name=None):
    """
    绘制不同空间点的 m_i(t) - t 曲线
    
    Args:
        data_source: fort.10 文件路径或 HDF5 数据库路径
        selected_indices: 要绘制的空间点索引列表，None 表示自动选择
        save_path: 图像保存路径，None 表示不保存
        shot_name: 如果是数据库，指定 shot 名称
    """
    # 读取数据
    print(f"读取数据: {data_source}")
    physical_quantities = load_data_from_source(data_source, shot_name)
    
    # 计算质量相关量
    m_it, time, xc = compute_mass_quantity(physical_quantities)
    n_spatial, n_time = m_it.shape
    
    print(f"数据形状: 空间点数={n_spatial}, 时间步数={n_time}")
    
    # 自动选择代表性的空间点（如果未指定）
    if selected_indices is None:
        # 选择几个代表性位置：开始、1/4、1/2、3/4、结束
        selected_indices = [
            0,
            n_spatial // 4,
            n_spatial // 2,
            3 * n_spatial // 4,
            n_spatial - 1
        ]
    
    # 转换时间单位：秒 -> 纳秒
    time_ns = time * 1e9
    
    # 创建图形
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # 绘制选定空间点的曲线
    for i in selected_indices:
        if i < n_spatial:
            # 获取初始位置作为标签
            x_initial = xc[i, 0]  # cm
            label = f"i={i} (x₀={x_initial*1e4:.1f} μm)"
            ax.plot(time_ns, m_it[i, :], linewidth=2, label=label, alpha=0.8)
    
    # 设置图形属性
    ax.set_xlabel('Time (ns)', fontsize=14, fontweight='bold')
    ax.set_ylabel(r'$m_i(t) = R_i(t) \times 4\pi x_i^2(t) \times dx$ (g/cm²)', fontsize=14, fontweight='bold')
    ax.set_title(r'Mass Quantity $m_i(t)$ vs Time for Different Spatial Points', 
                 fontsize=16, fontweight='bold', pad=20)
    ax.legend(loc='best', fontsize=11, framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.tick_params(labelsize=12)
    
    # 调整布局
    plt.tight_layout()
    
    # 保存或显示
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图像已保存: {save_path}")
    else:
        plt.show()
    
    return fig, ax


def plot_mass_time_heatmap(data_source, save_path=None, shot_name=None):
    """
    绘制 m_i(t) 的热图（空间-时间）
    
    Args:
        data_source: fort.10 文件路径或 HDF5 数据库路径
        save_path: 图像保存路径，None 表示不保存
        shot_name: 如果是数据库，指定 shot 名称
    """
    # 读取数据
    print(f"读取数据: {data_source}")
    physical_quantities = load_data_from_source(data_source, shot_name)
    
    # 计算质量相关量
    m_it, time, xc = compute_mass_quantity(physical_quantities)
    
    # 转换单位
    time_ns = time * 1e9  # s -> ns
    xc_um = xc[:, 0] * 1e4  # cm -> μm (使用初始位置)
    
    # 创建图形
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # 绘制热图
    im = ax.pcolormesh(time_ns, xc_um, m_it, 
                       shading='auto', cmap='viridis')
    
    # 添加颜色条
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label(r'$m_i(t) = R_i(t) \times 4\pi x_i^2(t) \times dx$ (g/cm²)', 
                   fontsize=12, fontweight='bold')
    
    # 设置图形属性
    ax.set_xlabel('Time (ns)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Initial Position (μm)', fontsize=14, fontweight='bold')
    ax.set_title(r'Mass Quantity $m_i(t)$ Heatmap', 
                 fontsize=16, fontweight='bold', pad=20)
    ax.tick_params(labelsize=12)
    
    # 调整布局
    plt.tight_layout()
    
    # 保存或显示
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图像已保存: {save_path}")
    else:
        plt.show()
    
    return fig, ax


if __name__ == "__main__":
    # 示例用法
    import argparse
    
    parser = argparse.ArgumentParser(description='绘制 m_i(t) 随时间变化曲线')
    parser.add_argument('--data', type=str, 
                       default="/mnt/shared/Learning/Documents/2025Au/高级专业研修课/icfcode/icf_ml_framework_/data/simu/fort10_database.h5", 
                       help='fort.10 文件路径或 HDF5 数据库路径')
    parser.add_argument('--shot', type=str, default=None,
                       help='Shot 名称（仅用于 HDF5 数据库）')
    parser.add_argument('--indices', type=int, nargs='+', default=(1, 30, 60, 100, 140, 170, 200),
                       help='要绘制的空间点索引列表')
    parser.add_argument('--save', type=str, default=None,
                       help='图像保存路径')
    parser.add_argument('--heatmap', action='store_true',
                       help='绘制热图而不是曲线图')
    
    args = parser.parse_args()
    
    if args.heatmap:
        plot_mass_time_heatmap(args.data, args.save, args.shot)
    else:
        plot_mass_time_curves(args.data, args.indices, args.save, args.shot)
