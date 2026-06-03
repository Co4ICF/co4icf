import os
import shlex
import sys
import subprocess
import logging
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# if str(PROJECT_ROOT) not in sys.path:
#     sys.path.insert(0, str(PROJECT_ROOT))

from scripts.raw2real import raw2real
from src.sampling import run_sampling
from src.fort10_reader import fort10_reader

from src.util.plot_sample import visualize_sampling_results
from src.util.plot_h5_database import plot_h5_database
from src.util.eval_sample import evaluate_sampling_quality 


logger = logging.getLogger(__name__)
logging.basicConfig(format='[%(asctime)s][%(name)s][%(levelname)s] %(message)s')

IS_DEBUGGING = hasattr(sys, 'gettrace') and sys.gettrace() is not None
logger.setLevel(logging.INFO) if IS_DEBUGGING else logger.setLevel(logging.WARNING)


def run_private_simu_cli(h5_file: str, task_name: str = "default") -> None:
    """Run the detached private simulation repository via an explicit CLI hook."""
    simu_cli = os.environ.get("ICF_SIMU_CLI")
    if not simu_cli:
        raise RuntimeError(
            "Simulation pipeline moved to the private repo under src/co4icf/pipeline/simu. "
            "Set ICF_SIMU_CLI to its launcher before invoking this workflow."
        )

    command = shlex.split(simu_cli) + ["--task-name", task_name, "--h5-file", h5_file]
    subprocess.run(command, check=True)


def main(sampler_type:str='PPCA'):
    logger.info("INFO MODE ENABLED")
    logger.warning(f"current path: {os.getcwd()}")

    # raw2real()
    # run_sampling(sampler_type)  # 对实验数据进行重采样
    # evaluate_sampling_quality()  # 评估采样质量
    # visualize_sampling_results()  # 可视化采样结果（可选）
    
    # run_private_simu_cli("exp.h5")  # 调用拆分后的私有 simu 仓库
    fort10_reader()  # 读取fort10文件并构建HDF5数据库
    # plot_h5_database()  # 可视化HDF5数据库内容（可选）


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--sampler_type', 
        type=str, 
        default='VAE',
        choices=['PPCA', 'VAE'],
        help='采样器类型: PPCA, VAE'
    )
    args = parser.parse_args()
    
    main(args.sampler_type)
    