# 【这个文件是做什么的】
# 它评估两个最简单的参考方法：保持当前速度直行、输出训练集平均轨迹。
# 这些结果相当于“最低分数线”：正式模型至少应该比简单基线更好。
#
# 【怎么运行】
# cd ~/workspace/RL
# source .venv/bin/activate
# vehicle-evaluate-baselines artifacts/vehicle_offline.npz --split validation
#
# 【输入和输出】
# 输入是已经构建好的 NPZ；--split 可选 train、validation 或 test。
# 结果直接以 JSON 打印在终端，不写模型文件，也不需要 GPU。
# 调参时看 validation；最终报告才看 test，不能拿 test 反复挑模型。

import argparse
import json

import numpy as np

from .dataset import VehicleOfflineDataset
from .geometry import trajectory_metrics


def evaluate_baselines(dataset, split="validation"):
    indices = dataset.indices(split)
    target = dataset.arrays["trajectory_actions"][indices]
    speeds = dataset.arrays["observations"][indices, 0]
    times = np.arange(1, dataset.action_shape[0] + 1, dtype=np.float32) / dataset.metadata["config"]["decision_hz"]
    straight = np.zeros_like(target)
    straight[:, :, 0] = speeds[:, None] * times[None, :]
    straight[:, :, 2] = speeds[:, None]
    mean_action = dataset.arrays["trajectory_actions"][dataset.indices("train")].mean(axis=0)
    mean_prediction = np.broadcast_to(mean_action, target.shape)
    return {"constant_velocity": trajectory_metrics(straight, target),
            "mean_trajectory": trajectory_metrics(mean_prediction, target)}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate simple trajectory baselines")
    parser.add_argument("dataset")
    parser.add_argument("--split", default="validation", choices=["train", "validation", "test"])
    args = parser.parse_args(argv)
    print(json.dumps(evaluate_baselines(VehicleOfflineDataset.load(args.dataset), args.split), indent=2))


if __name__ == "__main__":
    main()
