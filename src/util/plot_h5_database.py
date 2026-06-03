"""
Fort.10 HDF5数据库验证脚本

此脚本使用统一的Fort10Database接口来验证和可视化H5数据库。
所有的元数据信息都从数据库本身获取，符合HDF5最佳实践。

功能：
1. 验证H5数据库的完整性
2. 展示数据库结构和shot信息
3. 读取并显示示例数据
4. 绘制物理量时间序列曲线图

作者: Yuhan Wang
版本: 4.0
日期: 2025-09-25
"""

import logging
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
import os
import datetime as dt
from src.fort10_reader import Fort10Database

logger = logging.getLogger(__name__)

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'SimHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

# 获取项目根目录（基于当前文件位置）
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))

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
        timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    plots_dir = os.path.join(PROJECT_ROOT, 'outputs', 'plots', timestamp)
    os.makedirs(plots_dir, exist_ok=True)
    return plots_dir


class H5DatabaseValidator:
    """HDF5数据库验证器 - 使用Fort10Database统一接口"""
    
    def __init__(self, database_path=None):
        """
        初始化验证器
        
        Parameters:
        -----------
        database_path : str, optional
            H5数据库文件路径，如果为None则使用默认路径
        """
        if database_path is None:
            database_path = os.path.join(PROJECT_ROOT, 'data', 'simu', 'fort10.h5')
        self.database_path = database_path
        self.database = Fort10Database(database_path)
        self.database_info = {}
        self.shots_data = {}
        self.physical_quantities_config = {}
        
    def validate_database_exists(self):
        """验证数据库文件是否存在"""
        logger.info("=" * 60)
        logger.info("1. 数据库文件验证")
        logger.info("=" * 60)
        
        db_info = self.database.get_database_info()
        
        if db_info.get('exists', False):
            logger.info(f"✓ 数据库文件存在: {self.database_path}" 
                       f"\n✓ 文件大小: {db_info.get('file_size_mb', 0):.2f} MB" 
                       f"\n✓ 数据库版本: {db_info.get('database_version', 'N/A')}" 
                       f"\n✓ 创建时间: {db_info.get('created_time', 'N/A')}")
            return True
        else:
            error_msg = f"✗ 数据库文件不存在: {self.database_path}"
            if 'error' in db_info:
                error_msg += f"\n  错误信息: {db_info['error']}"
            logger.error(error_msg)
            return False
    
    def read_database_structure(self):
        """读取并展示数据库结构"""
        logger.info("\n" + "=" * 60)
        logger.info("2. 数据库结构分析")
        logger.info("=" * 60)
        
        try:
            # 获取数据库基本信息
            db_info = self.database.get_database_info()
            
            info_msg = "数据库基本信息:"
            for key, value in db_info.items():
                if key not in ['exists', 'shot_names']:
                    info_msg += f"\n  {key}: {value}"
            logger.info(info_msg)
            
            # 获取shots信息
            shot_names = db_info.get('shot_names', [])
            shot_count = len(shot_names)
            
            shots_msg = f"✓ 找到shots组，包含 {shot_count} 个shots:"
            for i, shot_name in enumerate(shot_names[:10], 1):  # 显示前10个
                shots_msg += f"\n  {i}. {shot_name}"
            
            if shot_count > 10:
                shots_msg += f"\n  ... 和其他 {shot_count - 10} 个shots"
            logger.info(shots_msg)
            
            # 分析第一个shot的结构
            if shot_count > 0:
                first_shot_name = shot_names[0]
                shot_analysis = self.database.analyze_shot_structure(first_shot_name)
                self._display_shot_structure(shot_analysis)
            
            # 获取物理量配置
            self.physical_quantities_config = self.database.get_physical_quantities_config()
            
            self.database_info = db_info
            return True
                
        except Exception as e:
            logger.error(f"✗ 读取数据库时出错: {e}")
            return False
    
    def _display_shot_structure(self, analysis):
        """显示shot结构分析"""
        msg = f"\n分析Shot结构 (以'{analysis['shot_name']}'为例):"
        
        # 显示info信息
        if 'info' in analysis:
            msg += "\n  info组属性:"
            for attr_name, attr_value in analysis['info'].items():
                msg += f"\n    {attr_name}: {attr_value}"
        else:
            msg += "\n  ✗ 缺少info组"
        
        # 显示physical_quantities信息
        if 'physical_quantities' in analysis:
            pq_info = analysis['physical_quantities']
            msg += f"\n  physical_quantities组 (包含{len(pq_info)}个物理量):"
            
            for qty_name, qty_info in pq_info.items():
                shape = qty_info['shape']
                dtype = qty_info['dtype']
                unit = qty_info['unit']
                description = qty_info['description']
                
                msg += f"\n    {qty_name}: {shape} {dtype} [{unit}] - {description}"
        else:
            msg += "\n  ✗ 缺少physical_quantities组"
        
        logger.info(msg)
    
    def load_sample_data(self):
        """加载所有shots的数据用于分析和绘图"""
        logger.info("\n" + "=" * 60)
        logger.info("3. 加载样本数据")
        logger.info("=" * 60)
        
        try:
            # 使用统一接口加载数据
            self.shots_data = self.database.load_all_shots_data()
            
            if not self.shots_data:
                logger.warning("✗ 数据库中不存在有效的shots数据")
                return False
                
            logger.info(f"✓ 成功加载 {len(self.shots_data)} 个shots的数据")
            
            # 统计物理量可用性
            self._print_quantity_statistics()
            
            return True
                
        except Exception as e:
            logger.error(f"✗ 加载数据时出错: {e}")
            return False
    
    def _print_quantity_statistics(self):
        """打印物理量统计信息"""
        # 使用数据库接口获取统计信息
        statistics = self.database.get_quantity_statistics()
        
        # 按可用性排序
        sorted_quantities = sorted(statistics.items(), key=lambda x: x[1]['count'], reverse=True)
        
        msg = "\n物理量可用性统计:\n" + "-" * 40
        for qty_name, stats in sorted_quantities:
            count = stats['count']
            total = stats['total_shots']
            percentage = stats['percentage']
            unit = stats['unit']
            msg += f"\n  {qty_name} [{unit}]: {count}/{total} shots ({percentage:.1f}%)"
        
        logger.info(msg)
    def display_sample_data(self):
        """展示示例数据统计"""
        logger.info("\n" + "=" * 60)
        logger.info("4. 示例数据展示")
        logger.info("=" * 60)
        
        if not self.shots_data:
            logger.warning("✗ 没有可展示的数据")
            return
        
        # 选择第一个shot展示详细信息
        first_shot_name = list(self.shots_data.keys())[0]
        first_shot_data = self.shots_data[first_shot_name]
        
        msg = f"展示Shot '{first_shot_name}' 的数据统计:\n" + "-" * 50
        
        for qty_name, qty_info in first_shot_data.items():
            data = qty_info['data']
            unit = qty_info['unit']
            description = qty_info['description']
            shape = qty_info['shape']
            
            msg += f"\n\n{qty_name} [{unit}] - {description}"
            msg += f"\n  形状: {shape}"
            
            if data.size > 0:
                # 数值统计
                if np.issubdtype(data.dtype, np.number):
                    msg += f"\n  数据类型: {data.dtype}"
                    msg += f"\n  数值范围: [{np.min(data):.6e}, {np.max(data):.6e}]"
                    msg += f"\n  平均值: {np.mean(data):.6e}"
                    
                    # 对于特殊情况的数据展示
                    if qty_name == 'TARGET' and len(shape) >= 1 and shape[0] == 3:
                        target_values = data.flatten()[:3]
                        msg += f"\n  TARGET参数: [{target_values[0]:.6f}, {target_values[1]:.6f}, {target_values[2]:.6f}]"
                    elif len(shape) >= 2 and shape[0] == 1:  # 标量时间序列
                        data_1d = data.flatten()
                        n_show = min(5, len(data_1d))
                        if n_show > 0:
                            msg += f"\n  前{n_show}个值: {data_1d[:n_show]}"
                            if len(data_1d) > n_show:
                                msg += f"\n  后{n_show}个值: {data_1d[-n_show:]}"
                else:
                    msg += f"\n  数据类型: {data.dtype} (非数值)"
            else:
                msg += "\n  数据为空"
        
        logger.info(msg)
    
    def plot_time_series(self, save_plot=True):
        """绘制物理量时间序列曲线图"""
        logger.info("\n" + "=" * 60)
        logger.info("5. 绘制物理量时间序列图")
        logger.info("=" * 60)
        
        if not self.shots_data:
            logger.warning("✗ 没有可绘制的数据")
            return
        
        # 定义要绘制的物理量（基于数据库配置）
        plot_quantities = [
            'TI_mean', 'V_mean', 'RHO_mean', 'RHORDT', 'LPOWER', 
            'XC_um'  # 使用新版的XC_um代替X_mean
        ]
        
        # 过滤出实际可用的物理量
        available_quantities = []
        for qty in plot_quantities:
            if any(qty in shot_data for shot_data in self.shots_data.values()):
                available_quantities.append(qty)
        
        if not available_quantities:
            logger.warning("✗ 没有可绘制的时间序列物理量")
            return
        
        logger.info(f"准备绘制 {len(available_quantities)} 个物理量的时间序列图")
        
        # 动态确定子图布局
        n_plots = len(available_quantities)
        if 'TARGET' in next(iter(self.shots_data.values()), {}):
            n_plots += 3  # 为三个TARGET参数留出位置
        
        # 计算合适的子图布局
        n_cols = 3
        n_rows = (n_plots + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 6*n_rows))
        axes = axes.flatten() if n_rows > 1 or n_cols > 1 else [axes]
        
        colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown', 'pink', 'gray']
        
        # 绘制每个物理量
        for i, qty_name in enumerate(available_quantities):
            ax = axes[i]
            self._plot_quantity_time_series(ax, qty_name, colors)
        
        # 绘制三个TARGET参数（如果存在）
        if 'TARGET' in next(iter(self.shots_data.values()), {}) and len(available_quantities) + 3 <= len(axes):
            target_axes = axes[len(available_quantities):len(available_quantities)+3]
            self._plot_target_parameters(target_axes)
        
        # 隐藏多余的子图
        for i in range(n_plots, len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        plt.suptitle('Fort.10 HDF5 Database - Physical Quantities Validation', 
                    fontsize=16, y=1.02)
        
        if save_plot:
            # 使用带时间戳的目录
            plots_dir = get_plots_dir()
            plot_path = os.path.join(plots_dir, "h5_database_validation.png")
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            logger.info(f"✓ 时间序列图已保存: {plot_path}")
        
        # 关闭图形以释放内存
        plt.close(fig)
        
        # 计算实际绘制的图表数量
        total_plots = len(available_quantities)
        if 'TARGET' in next(iter(self.shots_data.values()), {}):
            total_plots += 3  # 三个TARGET参数图
        
        logger.info(f"✓ 成功绘制 {len(available_quantities)} 个物理量的时间序列图 + 3个TARGET参数图")
    
    def _plot_quantity_time_series(self, ax, qty_name, colors):
        """绘制单个物理量的时间序列"""
        shots_with_data = []
        
        # 检查哪些shots有该物理量和TIME数据
        for shot_name, shot_data in self.shots_data.items():
            if qty_name in shot_data and 'TIME' in shot_data:
                shots_with_data.append(shot_name)
        
        if not shots_with_data:
            ax.text(0.5, 0.5, f'No {qty_name} data available', 
                   ha='center', va='center', transform=ax.transAxes, fontsize=12)
            ax.set_title(f'{qty_name}')
            return
        
        # 绘制每个shot的数据
        for j, shot_name in enumerate(shots_with_data):
            shot_data = self.shots_data[shot_name]
            
            # 获取时间和物理量数据
            time_data = shot_data['TIME']['data'].flatten() * 1e9  # 转换为纳秒
            qty_data = shot_data[qty_name]['data'].flatten()
            
            # 确保数据长度一致
            min_len = min(len(time_data), len(qty_data))
            time_data = time_data[:min_len]
            qty_data = qty_data[:min_len]
            
            # 应用单位转换和数据处理
            qty_data, unit = self._apply_unit_conversion(qty_name, qty_data, shot_data[qty_name]['unit'])
            
            # 绘制曲线
            color = colors[j % len(colors)]
            ax.plot(time_data, qty_data, 
                   color=color, linewidth=1.5, alpha=0.8, 
                   label=f'{shot_name}' if len(shots_with_data) <= 10 else None)
        
        # 从数据库配置获取描述信息
        description = self._get_quantity_description(qty_name)
        unit = self._get_display_unit(qty_name)
        
        ax.set_xlabel('Time (ns)')
        ax.set_ylabel(f'{qty_name} [{unit}]')
        ax.set_title(f'{qty_name} - {description}')
        ax.grid(True, alpha=0.3)
        
        # 根据shot数量决定是否显示图例
        if 1 < len(shots_with_data) <= 10:
            ax.legend(fontsize=8)
        elif len(shots_with_data) > 10:
            ax.set_title(f'{qty_name}\n(Total {len(shots_with_data)} shots)')
    
    def _get_quantity_description(self, qty_name):
        """从数据库配置获取物理量描述"""
        if self.physical_quantities_config and qty_name in self.physical_quantities_config:
            return self.physical_quantities_config[qty_name]['description']
        elif self.shots_data:
            # 从任意一个shot中获取描述
            for shot_data in self.shots_data.values():
                if qty_name in shot_data:
                    return shot_data[qty_name].get('description', qty_name)
        return qty_name
    
    def _apply_unit_conversion(self, qty_name, data, original_unit):
        """应用单位转换以便于可视化"""
        if qty_name == 'V_mean':
            # 速度取绝对值并转换为km/s
            data = np.abs(data) * 1e-5
            unit = 'km/s'
        elif qty_name == 'LPOWER':
            # 激光功率转换为PW
            data = data * 1e-19
            unit = 'PW'
        elif qty_name == 'XC_um':
            # XC_um已经是微米单位
            unit = 'μm'
        else:
            unit = original_unit
        
        return data, unit
    
    def _get_display_unit(self, qty_name):
        """获取显示用单位"""
        unit_map = {
            'V_mean': 'km/s',
            'LPOWER': 'PW',
            'XC_um': 'μm'
        }
        
        if qty_name in unit_map:
            return unit_map[qty_name]
        elif self.physical_quantities_config and qty_name in self.physical_quantities_config:
            return self.physical_quantities_config[qty_name]['unit']
        elif self.shots_data:
            # 从任意一个shot中获取单位
            for shot_data in self.shots_data.values():
                if qty_name in shot_data:
                    return shot_data[qty_name].get('unit', 'N/A')
        return 'N/A'
    
    def _plot_target_parameters(self, target_axes):
        """绘制三个TARGET参数分布"""
        target_data = []
        shot_names = []
        
        for shot_name, shot_data in self.shots_data.items():
            if 'TARGET' in shot_data:
                target_values = shot_data['TARGET']['data'].flatten()
                if len(target_values) >= 3:
                    target_data.append(target_values[:3])
                    shot_names.append(shot_name)
        
        if not target_data:
            for i, ax in enumerate(target_axes):
                ax.text(0.5, 0.5, f'No TARGET Parameter {i+1} data available', 
                       ha='center', va='center', transform=ax.transAxes, fontsize=12)
                ax.set_title(f'TARGET Parameter {i+1}')
            return
        
        target_array = np.array(target_data)
        n_shots = len(target_data)
        
        # 三个TARGET参数的名称和颜色
        param_names = ['TARGET Parameter 1', 'TARGET Parameter 2', 'TARGET Parameter 3']
        colors = ['red', 'green', 'blue']
        
        # 绘制三个TARGET参数
        for i in range(3):
            ax = target_axes[i]
            param_values = target_array[:, i]
            
            # 绘制散点图
            shot_indices = range(n_shots)
            ax.scatter(shot_indices, param_values, color=colors[i], alpha=0.7, s=50)
            
            # 添加统计信息
            mean_val = np.mean(param_values)
            std_val = np.std(param_values)
            
            # 添加平均值线
            ax.axhline(y=mean_val, color='darkblue', linestyle='--', alpha=0.8, 
                      label=f'Mean: {mean_val:.6f}')
            
            # 设置图表属性
            ax.set_xlabel('Shot Index')
            ax.set_ylabel(f'{param_names[i]} Value')
            ax.set_title(f'{param_names[i]}\nMean: {mean_val:.6f}, Std: {std_val:.6f}')
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
            
            # 如果shots不太多，可以显示部分shot名称
            if n_shots <= 20:
                step = max(1, n_shots // 8)
                ax.set_xticks(shot_indices[::step])
                ax.set_xticklabels([shot_names[j] for j in shot_indices[::step]], 
                                 rotation=45, ha='right', fontsize=7)
        
        logger.info("✓ 成功绘制 3 个TARGET参数分布图")
    
    
    def run_full_validation(self):
        """运行完整的验证流程"""
        logger.info("Fort.10 HDF5数据库验证程序")
        logger.info(f"时间: {dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # 1. 验证数据库文件存在
        if not self.validate_database_exists():
            return False
        
        # 2. 读取数据库结构
        if not self.read_database_structure():
            return False
        
        # 3. 加载样本数据
        if not self.load_sample_data():
            return False
        
        # 4. 展示样本数据
        self.display_sample_data()
        
        # 5. 绘制时间序列图
        self.plot_time_series()
        
        logger.warning("\n" + "=" * 60 + "\n验证完成!\n" + "=" * 60)
        
        return True


def plot_h5_database():
    """主函数"""
    # 使用默认路径（会自动从PROJECT_ROOT构建）
    validator = H5DatabaseValidator()
    success = validator.run_full_validation()
    
    if success:
        logger.info("\n✓ 数据库验证成功! 所有功能正常工作。")
    else:
        logger.error("\n✗ 数据库验证过程中发现问题，请检查上述输出。")


if __name__ == "__main__":
    plot_h5_database()
