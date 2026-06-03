import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.fort10_reader import Fort10Reader, Fort10Database


def load_data_from_source(data_source, shot_name=None):
    """从数据源加载物理量"""
    if data_source.endswith('.h5'):
        # 从 HDF5 数据库读取
        db = Fort10Database(data_source)
        available_shots = db.list_shots()
        print(f"avalable shots: {len(available_shots)}")
        
        if shot_name is None:
            shot_name = available_shots[0]
            print(f"自动选择 shot: {shot_name}")
        
        shot_data = db.get_shot_data(shot_name)
        physical_quantities = shot_data['physical_quantities']
        
        for qty_name, qty_data in physical_quantities.items():
            if 'attrs' in qty_data:
                attrs = qty_data['attrs']
                qty_data['type'] = attrs.get('type', 'unknown')
                qty_data['unit'] = attrs.get('unit', 'N/A')
                qty_data['description'] = attrs.get('description', 'N/A')
                qty_data['shape'] = qty_data['data'].shape
    else:
        reader = Fort10Reader(data_source)
        reader.read_and_parse()
        reader.extract_physical_quantities()
        physical_quantities = reader.physical_quantities
    
    return physical_quantities


def compute_mass_quantity(physical_quantities):
    """m_i(t) = R_i(t) * 4π * x_i(t)^2 * dx"""
    R = physical_quantities['R']['data']
    XC = physical_quantities['XC']['data']
    X = physical_quantities['X']['data']
    TIME = physical_quantities['TIME']['data'].flatten()
    dx = X[1:, :] - X[:-1, :]
    m_it = R * 4 * np.pi * XC**2 * dx
    return m_it, TIME, XC


def plot_line_curves(y_data, x_data=None, selected_indices=None, 
                    labels=None, title=None, xlabel=None, ylabel=None, 
                    show_legend=True, save_path=None, y_log=False, y_lim=None):
    """
    完全通用的线图绘制函数
    
    Args:
        y_data: Y轴数据 (2D数组: n_spatial × n_time 或 1D数组)
        x_data: X轴数据 (1D数组)，None时使用索引
        selected_indices: 要绘制的空间点索引列表，None时绘制所有
        labels: 每条线的标签列表
        title: 图标题
        xlabel: X轴标签
        ylabel: Y轴标签
        show_legend: 是否显示图例
        save_path: 保存路径
    
    Returns:
        fig, ax: 图形对象
    """
    # 处理数据维度
    if y_data.ndim == 1:
        y_data = y_data.reshape(1, -1)
    
    n_spatial, n_time = y_data.shape
    print(f"数据形状: 空间点数={n_spatial}, 时间步数={n_time}")
    
    # 处理X数据
    if x_data is None:
        x_data = np.arange(n_time)
    
    # 创建图形
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # 处理索引选择
    if selected_indices is None:
        indices_to_plot = range(n_spatial)
    else:
        indices_to_plot = [i for i in selected_indices if i < n_spatial]
    
    # 绘制线条
    for idx, i in enumerate(indices_to_plot):
        y_line = y_data[i, :]
        
        # 处理标签
        if labels is not None and idx < len(labels):
            label = labels[idx]
        else:
            label = f"i={i}"
        
        ax.plot(x_data, y_line, linewidth=2, label=label if show_legend else None, alpha=0.8)
    
    # 设置标签
    if xlabel is not None:
        ax.set_xlabel(xlabel, fontsize=14, fontweight='bold')
    if ylabel is not None:
        ax.set_ylabel(ylabel, fontsize=14, fontweight='bold')
    if title is not None:
        ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
    
    # 设置y轴范围
    if y_lim is not None:
        ax.set_ylim(y_lim)
    
    # 设置y轴log刻度
    if y_log:
        ax.set_yscale('log')
    
    # 图例和网格
    if show_legend and labels is not None:
        ax.legend(loc='best', fontsize=11, framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.tick_params(labelsize=12)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图像已保存: {save_path}")
        plt.close(fig)
    
    return fig, ax


def plot_heatmap_2d(z_data, x_data, y_data, title=None, xlabel=None, ylabel=None, 
                   zlabel=None, norm='linear', cmap='hot', save_path=None, y_lim=None):
    """
    完全通用的2D热图绘制函数
    
    Args:
        z_data: Z轴数据 (2D数组)
        x_data: X轴数据 (1D数组)
        y_data: Y轴数据 (1D数组)
        title: 图标题
        xlabel: X轴标签
        ylabel: Y轴标签
        zlabel: Z轴标签（颜色条）
        norm: 归一化方式 ('linear', 'log')
        cmap: 色彩映射
        save_path: 保存路径
    
    Returns:
        fig, ax: 图形对象
    """
    # 创建图形
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # 设置归一化
    if norm == 'log':
        norm_obj = matplotlib.colors.LogNorm(vmin=z_data.min()+1e-10, vmax=z_data.max())
    else:
        norm_obj = None
    
    # 绘制热图
    im = ax.pcolormesh(x_data, y_data, z_data, 
                       shading='auto', cmap=cmap, 
                       norm=norm_obj)
    
    # 添加颜色条
    if zlabel is not None:
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label(zlabel, fontsize=12, fontweight='bold')
    
    # 设置图形属性
    if xlabel is not None:
        ax.set_xlabel(xlabel, fontsize=14, fontweight='bold')
    if ylabel is not None:
        ax.set_ylabel(ylabel, fontsize=14, fontweight='bold')
    if title is not None:
        ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
    if y_lim:
        ax.set_ylim(y_lim)
    
    ax.tick_params(labelsize=12)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图像已保存: {save_path}")
        plt.close(fig)
    
    return fig, ax


def compute_ablation_boundary(physical_quantities, threshold_v=100):
    """
    计算烧蚀层脱落边界 i(t)
    
    Args:
        physical_quantities: 物理量数据字典
        method: 检测方法 ('velocity', 'gradient', 'density')
        threshold_v: 速度阈值，用于判断脱落边界
    
    Returns:
        i_ablation: 烧蚀边界索引数组，shape (n_time,)
        time_ns: 时间数组 (ns)
    """
    V = physical_quantities['V']['data']      # 速度
    XC = physical_quantities['XC']['data']    # 位置
    TIME = physical_quantities['TIME']['data'].flatten()
    
    n_spatial_V, n_time = V.shape
    n_spatial_XC, n_time_XC = XC.shape
    
    print(f"V shape: {V.shape}, XC shape: {XC.shape}")
    
    # 确保维度匹配，使用较小的空间维度
    n_spatial = min(n_spatial_V, n_spatial_XC)
    n_time = min(n_time, n_time_XC)
    
    time_ns = TIME[:n_time] * 1e9
    i_ablation = np.zeros(n_time, dtype=int)
    
    print(f"计算烧蚀边界: 空间点={n_spatial}, 时间步={n_time}")
    
    for t in range(n_time):
        v_t = V[:n_spatial, t]
        # 从外向内搜索，找到最后一个速度大于阈值的位置
        for i in range(n_spatial - 1, -1, -1):
            if v_t[i] < threshold_v:
                i_ablation[t] = i
                break
        else:
            # 如果没有找到满足条件的点，则设为最内层
            i_ablation[t] = 0

    return i_ablation, time_ns


def plot_ablation_boundary(data_source, shot_name=None, threshold_v=100, save_path=None):
    """
    绘制烧蚀层边界随时间演化
    
    Args:
        data_source: 数据源路径
        shot_name: shot名称
        method: 检测方法
        save_path: 保存路径
    """
    physical_quantities = load_data_from_source(data_source, shot_name)
    
    # 计算烧蚀边界
    i_ablation, time_ns = compute_ablation_boundary(physical_quantities, threshold_v=threshold_v)
    
    # 获取位置信息用于标签
    XC = physical_quantities['XC']['data']
    xc_um = XC * 1e4
    
    # 创建边界位置曲线
    boundary_positions = np.array([xc_um[i, t] for t, i in enumerate(i_ablation)])
    
    # 绘制结果
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    # 上图: 边界索引随时间变化
    ax1.plot(time_ns, i_ablation, 'b-', linewidth=2)
    ax1.set_xlabel('Time (ns)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Ablation Boundary Index i(t)', fontsize=12, fontweight='bold')
    ax1.set_title(f'Ablation Boundary Index Evolution (threshold={threshold_v})', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(labelsize=11)
    
    # 下图: 边界位置随时间变化
    ax2.plot(time_ns, boundary_positions, 'r-', linewidth=2)
    ax2.set_xlabel('Time (ns)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Ablation Boundary Position (μm)', fontsize=12, fontweight='bold')
    ax2.set_title(f'Ablation Boundary Position Evolution (threshold={threshold_v})', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.tick_params(labelsize=11)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"烧蚀边界图像已保存: {save_path}")
        plt.close(fig)
    
    return i_ablation, time_ns, boundary_positions


def save_or_show(fig, ax, save_path):
    """保存或显示图形"""
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图像已保存: {save_path}")
        plt.close(fig)
    else:
        plt.show()

if __name__ == "__main__":
    data_source = "/mnt/shared/Learning/Documents/2025Au/高级专业研修课/icfcode/icf_ml_framework_/data/simu/fort10_database.h5"
    shot_name = None
    selected_indices = tuple(range(0, 260, 20))
    output_dir = "/mnt/shared/Learning/Documents/2025Au/高级专业研修课/icfcode/icf_ml_framework_/outputs/plots"
    
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    physical_quantities = load_data_from_source(data_source, shot_name)
    
    R = physical_quantities['R']['data']                  # 密度 shape (n_spatial, n_time)
    XC = physical_quantities['XC']['data']                # 位置 shape (n_spatial, n_time)
    TIME = physical_quantities['TIME']['data'].flatten()  # 时间 shape (n_time,)

    init_xc = XC[:, 0].reshape(-1)                        # 初始位置分布 shape (n_spatial,)
    
    m_it, _, _ = compute_mass_quantity(physical_quantities)
    
    time_ns = TIME * 1e9  # s -> ns
    xc_um = XC * 1e4      # cm -> μm
    
    n_spatial, n_time = R.shape
    x_indices = np.arange(n_spatial)
    
    print(f"spatial grid points={n_spatial}, time steps={n_time}")

    # m_mean = np.mean(m_it, axis=1)
    # plot_line_curves(
    #     m_mean.reshape(1, -1), 
    #     x_indices,
    #     title=r'Mean Mass Quantity $\langle m_i \rangle_t$ vs Spatial Index',
    #     xlabel='Spatial Point Index i',
    #     ylabel=r'$\langle m_i \rangle_t$ (g/cm²)',
    #     save_path=f"{output_dir}/mass_mean_curves.png"
    # )

    # m_t0 = m_it[:, 0]
    # plot_line_curves(
    #     m_t0.reshape(1, -1), 
    #     x_indices,
    #     title=r'Mass Quantity $\langle m_i \rangle_t$ vs Spatial Index at $t_0$',
    #     xlabel='Spatial Point Index i',
    #     ylabel=r'$\langle m_i \rangle_t$ (g/cm²)',
    #     save_path=f"{output_dir}/mass_t0_curves.png"
    # )
    
    # rho_mean = np.mean(R, axis=1)
    # plot_line_curves(
    #     rho_mean.reshape(1, -1),
    #     x_indices,
    #     title=r'Mean Density $\langle \rho_i \rangle_t$ vs Spatial Index',
    #     xlabel='Spatial Point Index i',
    #     ylabel=r'$\langle \rho_i \rangle_t$ (g/cc)',
    #     save_path=f"{output_dir}/rho_index_curves.png"
    # )

    # rho_t0 = R[:, 0]
    # plot_line_curves(
    #     rho_t0.reshape(1, -1),
    #     x_indices,
    #     title=r'Density $\rho_i$ vs Spatial Index at $t_0$',
    #     xlabel='Spatial Point Index i',
    #     ylabel=r'$\rho_i$ (g/cc)',
    #     save_path=f"{output_dir}/rho_t0_curves.png"
    # )
    
    # labels = [f"i={i} (x₀={xc_um[i,0]:.1f} μm)" for i in selected_indices]
    # plot_line_curves(
    #     m_it,
    #     time_ns,
    #     selected_indices=selected_indices,
    #     labels=labels,
    #     title=r'Mass Quantity $m_i(t)$ vs Time for Selected Spatial Points',
    #     xlabel='Time (ns)',
    #     ylabel=r'$m_i(t) = R_i(t) \times 4\pi x_i^2(t) \times dx$ (g/cm²)',
    #     show_legend=True,
    #     save_path=f"{output_dir}/mass_time_curves.png"
    # )
    
    # plot_line_curves(
    #     R,
    #     time_ns,
    #     selected_indices=selected_indices,
    #     labels=labels,
    #     title=r'Density $\rho_i(t)$ vs Time for Selected Spatial Points',
    #     xlabel='Time (ns)',
    #     ylabel=r'$\rho_i(t)$ (g/cc)',
    #     show_legend=True,
    #     y_log=True,
    #     save_path=f"{output_dir}/rho_time_curves.png"
    # )
    
    # plot_line_curves(
    #     xc_um,
    #     time_ns,
    #     selected_indices=list(range(n_spatial)),
    #     labels=None,
    #     show_legend=False,
    #     title=f'Position Evolution x_i(t) for All {n_spatial} Spatial Points',
    #     xlabel='Time (ns)',
    #     ylabel='Position x_i(t) (μm)',
    #     y_lim=(0, 800),
    #     save_path=f"{output_dir}/x_time_curves.png"
    # )
    
    # plot_heatmap_2d(
    #     m_it,
    #     time_ns,
    #     xc_um,
    #     title=r'Mass Quantity $m_i(t)$ Space-Time Heatmap',
    #     xlabel='Time (ns)',
    #     ylabel='Position x (μm)',
    #     zlabel=r'$m_i(t) = R_i(t) \times 4\pi x_i^2(t) \times dx$ (g/cm²)',
    #     norm='log',
    #     y_lim=(0, 800),
    #     save_path=f"{output_dir}/mass_time_heatmap.png"
    # )
    
    # plot_heatmap_2d(
    #     R,
    #     time_ns,
    #     xc_um,
    #     title=r'Density $\rho(x,t)$ Space-Time Heatmap',
    #     xlabel='Time (ns)',
    #     ylabel='Position x (μm)',
    #     zlabel=r'Density $\rho(x,t)$ (g/cc)',
    #     norm='log',
    #     y_lim=(0, 800),
    #     save_path=f"{output_dir}/rho_x_t_heatmap.png"
    # )


    # V = physical_quantities['V']['data']                  # 速度 v_i(t) (cm/s), shape (n_spatial, n_time)
    # if V.shape != (n_spatial, n_time):
    #     print(f"Warning: V shape {V.shape} doesn't match expected ({n_spatial}, {n_time})")
    #     if V.shape[0] == n_spatial + 1:  # 可能多了一个网格点
    #         V = V[:-1, :]
    #     elif V.shape[1] == n_time + 1:  # 可能多了一个时间点
    #         V = V[:, :-1]
    # plot_heatmap_2d(
    #     V,
    #     time_ns,
    #     xc_um,
    #     title=r'Velocity $v_i(t)$ Space-Time Heatmap',
    #     xlabel='Time (ns)',
    #     ylabel='Position x (μm)',
    #     zlabel=r'Velocity $v_i(t)$ (cm/s)',
    #     norm='linear',
    #     cmap='viridis',
    #     y_lim=(0, 800),
    #     save_path=f"{output_dir}/velocity_time_heatmap.png"
    # )

    # i_ablation_vel, time_ns_boundary, boundary_pos_vel = plot_ablation_boundary(
    #     data_source,
    #     shot_name,
    #     threshold_v=100,
    #     save_path=f"{output_dir}/ablation_boundary_velocity.png",
    # )

    # Ti profile heatmap

    TI = physical_quantities['TI']['data']  # Ti温度 profile, shape (n_spatial, n_time)

    plot_heatmap_2d(
        TI,
        time_ns,
        xc_um,
        title=r'Ti Temperature $T_i(t)$ Space-Time Heatmap',
        xlabel='Time (ns)',
        ylabel='Position x (μm)',
        zlabel=r'Ti Temperature $T_i(t)$ (eV)',
        norm='linear',
        cmap='hot',
        y_lim=(0, 800),
        save_path=f"{output_dir}/ti_temperature_time_heatmap.png"
    )
    