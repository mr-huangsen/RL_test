# 【用途】生成数据集时计算输入归一化参数，不是需要单独运行的脚本。
# 障碍物空槽位不能参加均值/标准差统计；同一特征跨障碍物槽位与历史帧共用参数。
# 只使用训练集。参数仍保存为原来的逐维mean/std，旧评估/导出读取方式不变。
import numpy as np

from .feature_layout import (
    STATIC_OBSTACLE_SLICE, STATIC_OBSTACLE_FEATURES,
    DYNAMIC_OBSTACLE_HISTORY_SLICE, DYNAMIC_OBSTACLE_FEATURES,
    PRESERVE_UNNORMALIZED_INDICES,
)

NORMALIZATION_REVISION = "masked_shared_obstacles_v1"


def observation_normalization_statistics(training_observations):
    """返回展开后的mean/std；静态和动态分别统计，不改变其他连续特征规则。

    例如动态relative_x的所有有效障碍物、20个历史时刻共用一个均值/标准差，
    不再为第8个障碍物的第1帧单独统计。sin/cos直接保留[-1,1]物理值。
    障碍物连续特征的缩放分母至少为1（位置/尺寸为1米，速度为1米/秒），
    防止几乎不变化的特征被微小标准差放大。没有有效对象时使用mean=0/std=1。
    不剪裁原始值，不使用验证/测试集统计，也不改已有数据文件。
    """
    values = np.asarray(training_observations, dtype=np.float32)
    if values.ndim != 2 or len(values) == 0:
        raise ValueError("Normalization requires nonempty training observations")
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    std[std < 1e-4] = 1.0
    for section, fields in (
        (STATIC_OBSTACLE_SLICE, STATIC_OBSTACLE_FEATURES),
        (DYNAMIC_OBSTACLE_HISTORY_SLICE, DYNAMIC_OBSTACLE_FEATURES),
    ):
        objects = values[:, section].reshape(-1, len(fields))
        valid = objects[:, fields.index("valid_mask")] > 0.5
        valid_objects = objects[valid]
        group_mean = np.zeros(len(fields), dtype=np.float32)
        group_std = np.ones(len(fields), dtype=np.float32)
        if len(valid_objects):
            group_mean = valid_objects.mean(axis=0, dtype=np.float64).astype(np.float32)
            group_std = np.maximum(valid_objects.std(axis=0, dtype=np.float64), 1.0).astype(np.float32)
        for field in ("heading_cos", "heading_sin", "valid_mask"):
            group_mean[fields.index(field)] = 0.0
            group_std[fields.index(field)] = 1.0
        mean[section] = np.tile(group_mean, (section.stop-section.start)//len(fields))
        std[section] = np.tile(group_std, (section.stop-section.start)//len(fields))
    # 类型编号、有效mask等离散输入本来就不归一化，保存的参数也明确采用恒等变换。
    mean[list(PRESERVE_UNNORMALIZED_INDICES)] = 0.0
    std[list(PRESERVE_UNNORMALIZED_INDICES)] = 1.0
    return mean, std


def require_corrected_normalization(metadata):
    """旧数据可用于旧模型评估，但不能无提示地继续本次修复后的RL训练。"""
    if metadata.get("observation_normalization_revision") != NORMALIZATION_REVISION:
        raise ValueError("Dataset uses old obstacle normalization. Rebuild the dataset and retrain BC before RL training.")
