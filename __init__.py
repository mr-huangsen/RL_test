# 【这个文件是做什么的】
# 这是 vehicle_rl Python 包的“总入口/目录页”。
# 当其他代码写 `import vehicle_rl` 时，Python 会先执行这里，并把常用类暴露出去。
#
# 【你需要运行它吗】
# 不需要，也不要执行 `python vehicle_rl/__init__.py`。
# 它不负责数据处理或训练，只负责组织 DatasetConfig、VehicleOfflineDataset、
# BicycleModel、VehicleTrajectoryEnv、TrajectoryTracker 等常用对象。
#
# 【初学者提示】
# 想构建数据请用 vehicle-build-dataset；想训练请用 vehicle-train-bc 等命令。

"""Trajectory-action offline RL toolkit for vehicle logs."""

from .config import DatasetConfig, RewardConfig, TrackerConfig
from .dataset import VehicleOfflineDataset
from .dynamics import BicycleModel, VehicleModelParams
from .env import VehicleTrajectoryEnv
from .tracker import TrajectoryTracker

__all__ = [
    "DatasetConfig", "RewardConfig", "TrackerConfig",
    "VehicleOfflineDataset", "BicycleModel", "VehicleModelParams",
    "VehicleTrajectoryEnv", "TrajectoryTracker",
]
