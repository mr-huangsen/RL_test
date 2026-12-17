# 【最新修改：2026-10-27】仅适配历史reward配置读取：忽略已注释停用的四项权重。
# 不修改评估指标、模型加载、数据划分或历史NPZ中的reward值。
# 【这个文件是做什么的】
# 这是训练完成后的统一测试程序，负责两件事：
# 1. 把原测试集与“新采集数据中选出的完整 episode”合成专用评估 NPZ。
# 2. 在同一个 test split 上公平比较 BC、TD3+BC、IQL，并做短时车辆模型诊断。
#
# 【它会输出什么】
# evaluation.json：完整机器可读报告；summary.csv：模型/基线总指标；
# episode_metrics.csv：每个驾驶 episode 的指标；scene_metrics.csv：静止、直行、
# 转弯、加速、制动、倒车和近障碍物等场景的独立指标；
# horizon_metrics.csv：1秒、2秒、5秒、8秒路径的 ADE/FDE 分段指标。
# 测试不会修改模型权重。
# metric_definitions_zh.json：每个英文指标列名对应的中文名称、单位和详细解释。
#
# 【最常看的两个误差】
# ade_m：平均位移误差。当前 v6 每条样本预测未来8秒的80个点。
#        模型输出 s/l/v 后，会先转回 x/y/v，再逐点计算预测位置和真实位置的距离。
# fde_m：最终位移误差。只计算大约8秒后第80个点与真实终点的距离；单位是米，越小越好。
# ade/fde 的 1s、2s、5s 分段指标：
#        例如 ade_2s_m 只看前2秒路径点的平均误差；
#        fde_2s_m 只看第2秒那个轨迹点的误差。
#
# 【重要限制】
# 短时仿真使用历史道路和障碍物回放，不是完整闭环交通仿真，更不是实车安全证明。
# 新数据只进入测试集；模型归一化必须使用各自 checkpoint 保存的旧训练集统计量。

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import RewardConfig
from .dataset import VehicleOfflineDataset
from .dynamics import BicycleModel, VehicleModelParams
from .env import VehicleTrajectoryEnv
from .feature_layout import (
    OBSTACLE_COUNT,
    OBSTACLE_FEATURE_COUNT,
    OBSTACLE_SLICE,
    PRESERVE_UNNORMALIZED_INDICES,
    ROAD_POINTS_PER_POLYLINE,
    ROAD_POINT_FEATURE_COUNT,
    ROAD_POLYLINE_COUNT,
    ROAD_POLYLINE_NAMES,
    ROAD_POLYLINE_SLICE,
)
from .geometry import point_in_polygon, slv_to_xyv, trajectory_geometry
from .tracker import TrajectoryTracker


METRIC_DEFINITIONS_ZH = {
    "samples": {"中文名": "样本数量", "单位": "条", "解释": "参与当前统计范围的测试数据帧数量。"},
    "ade_m": {
        "中文名": "平均位移误差（ADE）", "单位": "米",
        "解释": "每条轨迹的所有未来点分别计算预测位置与真实位置的二维距离，再对所有点和样本取平均；越小越好。",
    },
    "fde_m": {
        "中文名": "最终位移误差（FDE）", "单位": "米",
        "解释": "只计算最后一个未来点（当前 v6 配置约为8秒后）与真实终点的二维距离，再对样本取平均；越小越好。",
    },
    "ade_1s_m": {
        "中文名": "1秒路径平均位移误差", "单位": "米",
        "解释": "只看未来前1秒内的路径点，计算预测位置与真实位置的平均二维距离；越小越好。",
    },
    "fde_1s_m": {
        "中文名": "1秒路径最终位移误差", "单位": "米",
        "解释": "只看未来第1秒那个路径点，计算预测位置与真实位置的二维距离；越小越好。",
    },
    "ade_2s_m": {
        "中文名": "2秒路径平均位移误差", "单位": "米",
        "解释": "只看未来前2秒内的路径点，计算预测位置与真实位置的平均二维距离；越小越好。",
    },
    "fde_2s_m": {
        "中文名": "2秒路径最终位移误差", "单位": "米",
        "解释": "只看未来第2秒那个路径点，计算预测位置与真实位置的二维距离；越小越好。",
    },
    "ade_5s_m": {
        "中文名": "5秒路径平均位移误差", "单位": "米",
        "解释": "只看未来前5秒内的路径点，计算预测位置与真实位置的平均二维距离；越小越好。",
    },
    "fde_5s_m": {
        "中文名": "5秒路径最终位移误差", "单位": "米",
        "解释": "只看未来第5秒那个路径点，计算预测位置与真实位置的二维距离；越小越好。",
    },
    "ade_8s_m": {
        "中文名": "8秒路径平均位移误差", "单位": "米",
        "解释": "当前 v6 自车完整输出为8秒；这里统计完整8秒路径的平均二维距离误差。",
    },
    "fde_8s_m": {
        "中文名": "8秒路径最终位移误差", "单位": "米",
        "解释": "当前 v6 自车完整输出为8秒；这里统计第8秒终点的二维距离误差。",
    },
    "speed_mae_mps": {
        "中文名": "速度平均绝对误差", "单位": "米/秒",
        "解释": "10个未来点的预测速度与真实速度之差的绝对值平均；越小越好。",
    },
    "smoothness_m": {
        "中文名": "轨迹不平滑程度", "单位": "米",
        "解释": "相邻路径位移变化量的平均值，用于发现忽左忽右或点间距突变；越小通常越平滑。",
    },
    "curvature_violation_mean": {
        "中文名": "曲率超限平均值", "单位": "1/米",
        "解释": "只统计预测曲率超过允许上限的部分；近静止的短位移段不计算曲率，越小越好。",
    },
    "road_point_offroad_rate": {
        "中文名": "路径点越界比例", "单位": "比例",
        "解释": "所有预测路径点中落到当前道路左右边界之外的比例；越小越好。",
    },
    "trajectory_offroad": {
        "中文名": "整条轨迹越界率", "单位": "比例",
        "解释": "只要一条预测轨迹至少有一个点越界，就记为越界；这里是越界轨迹占比，越小越好。",
    },
    "static_collision_proxy": {
        "中文名": "静态障碍物碰撞代理率", "单位": "比例",
        "解释": "假设当前障碍物静止时，预测路径与障碍物距离小于0.6米的样本比例；仅是离线代理指标。",
    },
    "minimum_static_obstacle_distance_m": {
        "中文名": "最小静态障碍物距离", "单位": "米",
        "解释": "预测路径点到有效障碍物的最小距离；没有障碍物的样本不会进入有限值平均。",
    },
    "action_ood_mse": {
        "中文名": "动作分布外偏离程度", "单位": "归一化均方误差",
        "解释": "预测轨迹相对真实动作在训练动作尺度下的均方差，用于发现策略输出偏离历史数据分布；越小通常越保守。",
    },
}


def _completed_episode_ids(dataset):
    result = []
    for episode_id in np.unique(dataset.arrays["episode_ids"]):
        mask = dataset.arrays["episode_ids"] == episode_id
        if dataset.arrays["terminals"][mask].any() and not dataset.arrays["timeouts"][mask].any():
            result.append(int(episode_id))
    return result


def extend_test_dataset(base, new, base_recording_id, new_recording_id,
                        new_test_episodes=2, seed=7):
    """Append selected complete new episodes to test while preserving base normalization."""
    if base.observation_dim != new.observation_dim or base.action_shape != new.action_shape:
        raise ValueError("Base and new recordings have incompatible observation/action shapes")
    base_layout = base.metadata.get("observation_layout", {})
    new_layout = new.metadata.get("observation_layout", {})
    if base_layout.get("version") != new_layout.get("version"):
        raise ValueError("Base and new recordings use different observation layout versions")
    completed = _completed_episode_ids(new)
    if new_test_episodes < 1 or new_test_episodes > len(completed):
        raise ValueError(
            "new_test_episodes must be between 1 and %d complete episodes" % len(completed))
    rng = np.random.default_rng(seed)
    selected_episodes = sorted(
        int(value) for value in rng.choice(completed, size=new_test_episodes, replace=False))
    selected_mask = np.isin(new.arrays["episode_ids"], selected_episodes)
    selected_count = int(selected_mask.sum())
    if selected_count == 0:
        raise ValueError("The selected new episodes contain no transitions")

    base_count = len(base)
    base_episode_ids = np.asarray(base.arrays["episode_ids"], dtype=np.int32)
    next_episode_id = int(base_episode_ids.max()) + 1 if base_count else 0
    episode_map = {
        source_id: next_episode_id + offset
        for offset, source_id in enumerate(selected_episodes)
    }
    selected_source_episode_ids = np.asarray(
        new.arrays["episode_ids"][selected_mask], dtype=np.int32)
    selected_global_episode_ids = np.asarray(
        [episode_map[int(value)] for value in selected_source_episode_ids], dtype=np.int32)

    arrays = {}
    excluded = {"splits", "episode_ids", "recording_ids", "source_episode_ids", "is_new_test"}
    for key, base_values in base.arrays.items():
        if key in excluded or len(base_values) != base_count:
            continue
        if key not in new.arrays:
            raise ValueError("New recording is missing array '%s'" % key)
        new_values = new.arrays[key][selected_mask]
        if base_values.shape[1:] != new_values.shape[1:]:
            raise ValueError("Array '%s' has incompatible shapes" % key)
        arrays[key] = np.concatenate([base_values, new_values], axis=0)

    arrays["splits"] = np.concatenate([
        np.asarray(base.arrays["splits"]),
        np.full(selected_count, "test", dtype="<U10"),
    ])
    arrays["episode_ids"] = np.concatenate([base_episode_ids, selected_global_episode_ids])
    base_source_episode_ids = np.asarray(
        base.arrays.get("source_episode_ids", base_episode_ids), dtype=np.int32)
    arrays["source_episode_ids"] = np.concatenate([
        base_source_episode_ids, selected_source_episode_ids])
    base_recordings = np.asarray(
        base.arrays.get(
            "recording_ids",
            np.full(base_count, base_recording_id, dtype="<U32")))
    arrays["recording_ids"] = np.concatenate([
        base_recordings,
        np.full(selected_count, new_recording_id, dtype="<U32"),
    ])
    arrays["is_new_test"] = np.concatenate([
        np.zeros(base_count, dtype=np.bool_),
        np.ones(selected_count, dtype=np.bool_),
    ])

    metadata = copy.deepcopy(base.metadata)
    base_completion = metadata.get("episode_completion", {})
    merged_completion = {str(key): bool(value) for key, value in base_completion.items()}
    for source_id, global_id in episode_map.items():
        merged_completion[str(global_id)] = True
    metadata["episode_completion"] = merged_completion
    metadata["episodes"] = int(len(np.unique(arrays["episode_ids"])))
    metadata["evaluation_extension"] = {
        "base_recording_id": base_recording_id,
        "new_recording_id": new_recording_id,
        "available_complete_new_episode_ids": completed,
        "selected_new_episode_ids": selected_episodes,
        "new_test_episode_count": int(new_test_episodes),
        "new_test_transition_count": selected_count,
        "selection_seed": int(seed),
        "normalization_source": "base dataset only",
        "unselected_new_data_included": False,
    }
    return VehicleOfflineDataset(arrays, metadata)


def build_evaluation_dataset_main(argv=None):
    parser = argparse.ArgumentParser(
        description="Append selected complete episodes from a new recording to the test split")
    parser.add_argument("--base-dataset", default="artifacts/vehicle_offline.npz")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--base-recording-id", default=None)
    parser.add_argument("--new-recording-id", required=True)
    parser.add_argument("--new-test-episodes", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", default="artifacts/evaluation/vehicle_test_with_new.npz")
    args = parser.parse_args(argv)
    base = VehicleOfflineDataset.load(args.base_dataset)
    base_recording_id = args.base_recording_id or base.metadata.get("recording_id", "base")
    new = VehicleOfflineDataset.from_csv(
        args.data_dir, recording_id=args.new_recording_id)
    combined = extend_test_dataset(
        base, new, base_recording_id, args.new_recording_id,
        new_test_episodes=args.new_test_episodes, seed=args.seed)
    combined.metadata["evaluation_extension"]["base_dataset"] = str(args.base_dataset)
    combined.save(args.output)
    extension = combined.metadata["evaluation_extension"]
    print(json.dumps({
        "saved": str(args.output),
        "transitions": len(combined),
        "test_transitions": len(combined.indices("test")),
        "selected_new_episode_ids": extension["selected_new_episode_ids"],
        "new_test_transitions": extension["new_test_transition_count"],
    }, ensure_ascii=False, indent=2))


def _normalize_with_metadata(values, metadata):
    values = np.asarray(values, dtype=np.float32)
    mean = np.asarray(metadata["observation_mean"], dtype=np.float32)
    std = np.asarray(metadata["observation_std"], dtype=np.float32)
    if values.shape[-1] != len(mean) or len(mean) != len(std):
        raise ValueError("Checkpoint normalization dimensions do not match evaluation observations")
    normalized = (values - mean) / std
    mask_indices = metadata.get("observation_layout", {}).get(
        "preserve_unnormalized_indices", PRESERVE_UNNORMALIZED_INDICES)
    normalized[..., mask_indices] = values[..., mask_indices]
    return normalized.astype(np.float32)


def _predict_checkpoint(checkpoint_path, observations, action_shape, device, batch_size):
    import torch
    from .models import TrajectoryActor, actor_plan_output

    checkpoint = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    from .feature_layout import validate_checkpoint_pose_layout
    validate_checkpoint_pose_layout(checkpoint["metadata"])
    observation_dim = int(checkpoint["observation_dim"])
    action_dim = int(checkpoint["action_dim"])
    if observations.shape[1] != observation_dim:
        raise ValueError(
            "%s expects observation_dim=%d, evaluation data has %d"
            % (checkpoint_path, observation_dim, observations.shape[1]))
    if int(np.prod(action_shape)) != action_dim:
        raise ValueError("Checkpoint planning action_dim does not match evaluation action shape")
    training = checkpoint.get("training", {})
    from .feature_layout import validate_v9_training_metadata
    validate_v9_training_metadata(training)
    hidden_dim = int(training.get("hidden_dim", 256))
    attention_heads = int(training.get("attention_heads", 4))
    self_attention_layers = int(training.get("self_attention_layers", 2))
    dropout = float(training.get("dropout", 0.1))
    plan_decoder_layers = int(training.get("plan_decoder_layers", 2))
    actor = TrajectoryActor(
        observation_dim,
        action_dim,
        hidden_dim,
        attention_heads=attention_heads,
        self_attention_layers=self_attention_layers,
        dropout=dropout,
        plan_decoder_layers=plan_decoder_layers,
        # 旧模型缺少此字段，必须继续按 Tanh 推理。
        plan_output_activation=training.get("plan_output_activation", "tanh"),
        # 缺少字段的旧模型使用 tanh，保持其原始预测及规划特征行为。
        obstacle_output_activation=training.get("obstacle_output_activation", "tanh"),
    ).to(device)
    actor.load_state_dict(checkpoint["model"], strict=True)
    actor.eval()
    normalized = _normalize_with_metadata(observations, checkpoint["metadata"])
    outputs = []
    with torch.no_grad():
        for start in range(0, len(normalized), batch_size):
            batch = torch.from_numpy(normalized[start:start + batch_size]).to(device)
            outputs.append(actor_plan_output(actor(batch)).cpu().numpy())
    normalized_actions = np.concatenate(outputs, axis=0).reshape((-1,) + tuple(action_shape))
    center = np.asarray(checkpoint["metadata"]["action_center"], dtype=np.float32)
    scale = np.asarray(checkpoint["metadata"]["action_scale"], dtype=np.float32)
    predictions = normalized_actions * scale + center
    information = {
        "path": str(checkpoint_path),
        "training": checkpoint.get("training", {}),
        "observation_dim": observation_dim,
        "action_dim": action_dim,
    }
    return predictions.astype(np.float32), scale, information


def _road_polygon(observation):
    road = observation[ROAD_POLYLINE_SLICE].reshape(
        ROAD_POLYLINE_COUNT, ROAD_POINTS_PER_POLYLINE, ROAD_POINT_FEATURE_COUNT)
    left = road[ROAD_POLYLINE_NAMES.index("left_boundary_points")]
    right = road[ROAD_POLYLINE_NAMES.index("right_boundary_points")]
    mask_index = ROAD_POINT_FEATURE_COUNT - 1
    left = left[left[:, mask_index] > 0.5, :2]
    right = right[right[:, mask_index] > 0.5, :2]
    if len(left) < 2 or len(right) < 2:
        return np.empty((0, 2), dtype=np.float32)
    return np.vstack([left, right[::-1]])


def _centerline_from_observation(observation):
    road = observation[ROAD_POLYLINE_SLICE].reshape(
        ROAD_POLYLINE_COUNT, ROAD_POINTS_PER_POLYLINE, ROAD_POINT_FEATURE_COUNT)
    center = road[ROAD_POLYLINE_NAMES.index("centerline_points")]
    return center[center[:, ROAD_POINT_FEATURE_COUNT - 1] > 0.5, :2]


def _actions_to_metric_xy(actions, observations, metadata):
    coordinate = metadata.get("action_coordinate") or metadata.get(
        "observation_layout", {}).get("ego_action_coordinate")
    if coordinate != "centerline_frenet_slv":
        return np.asarray(actions, dtype=np.float32)
    converted = []
    for action, observation in zip(np.asarray(actions), np.asarray(observations)):
        converted.append(slv_to_xyv(action, _centerline_from_observation(observation)))
    return np.asarray(converted, dtype=np.float32)


def _sample_metric_arrays(prediction, target, observations, action_scale, reward_config,
                          decision_hz=10.0, action_ood_mse=None):
    # prediction/target 的形状都是 [样本数, 未来点, 3个量(x,y,速度)]。
    # position_error 保存每个未来点的二维欧氏距离，形状为 [样本数, 未来点数]。
    position_error = np.linalg.norm(prediction[:, :, :2] - target[:, :, :2], axis=2)
    speed_error = np.abs(prediction[:, :, 2] - target[:, :, 2])
    origin = np.zeros((len(prediction), 1, 2), dtype=np.float32)
    displacement = np.diff(np.concatenate([origin, prediction[:, :, :2]], axis=1), axis=1)
    smoothness = np.linalg.norm(np.diff(displacement, axis=1), axis=2).mean(axis=1)
    curvature_violation = np.zeros(len(prediction), dtype=np.float64)
    for index, trajectory in enumerate(prediction):
        _, curvature, _ = trajectory_geometry(trajectory)
        curvature_violation[index] = np.mean(
            np.maximum(np.abs(curvature) - reward_config.max_curvature, 0.0))

    point_offroad = np.full(len(prediction), np.nan, dtype=np.float64)
    trajectory_offroad = np.full(len(prediction), np.nan, dtype=np.float64)
    collision_proxy = np.zeros(len(prediction), dtype=np.float64)
    minimum_obstacle_distance = np.full(len(prediction), np.inf, dtype=np.float64)
    collision_distance = 0.6
    for index, (trajectory, observation) in enumerate(zip(prediction, observations)):
        polygon = _road_polygon(observation)
        if len(polygon):
            outside = np.asarray([
                not point_in_polygon(point, polygon) for point in trajectory[:, :2]
            ], dtype=np.float64)
            point_offroad[index] = outside.mean()
            trajectory_offroad[index] = float(outside.any())
        obstacles = observation[OBSTACLE_SLICE].reshape(
            OBSTACLE_COUNT, OBSTACLE_FEATURE_COUNT)
        obstacles = obstacles[obstacles[:, OBSTACLE_FEATURE_COUNT - 1] > 0.5]
        if len(obstacles):
            distances = np.linalg.norm(
                trajectory[:, None, :2] - obstacles[None, :, :2], axis=2)
            minimum_obstacle_distance[index] = float(distances.min())
            collision_proxy[index] = float(distances.min() < collision_distance)

    if action_ood_mse is None:
        normalized_difference = (prediction - target) / np.maximum(action_scale, 1e-6)
        action_ood_mse = np.mean(normalized_difference ** 2, axis=(1, 2))
    else:
        action_ood_mse = np.asarray(action_ood_mse, dtype=np.float64)
    result = {
        # ADE：一条轨迹全部未来点的距离误差平均值，单位米。后续还会在所有样本上再取平均。
        "ade_m": position_error.mean(axis=1),
        # FDE：只取最后一个预测终点的距离误差，单位米；v6 默认约8秒。
        "fde_m": position_error[:, -1],
        "speed_mae_mps": speed_error.mean(axis=1),
        "smoothness_m": smoothness,
        "curvature_violation_mean": curvature_violation,
        "road_point_offroad_rate": point_offroad,
        "trajectory_offroad": trajectory_offroad,
        "static_collision_proxy": collision_proxy,
        "minimum_static_obstacle_distance_m": minimum_obstacle_distance,
        "action_ood_mse": action_ood_mse,
    }
    # 分段路径误差：
    # 1s ADE = 只看前1秒所有路径点的平均误差；
    # 1s FDE = 只看第1秒那个路径点的误差。
    # 2s、5s、8s 同理。如果以后点数或频率变化，也按 dataset 里的 decision_hz 自动换算。
    total_points = position_error.shape[1]
    safe_hz = float(decision_hz) if float(decision_hz) > 0.0 else 10.0
    for seconds in (1, 2, 5, 8):
        point_count = int(round(float(seconds) * safe_hz))
        point_count = max(1, min(total_points, point_count))
        result["ade_%ds_m" % seconds] = position_error[:, :point_count].mean(axis=1)
        result["fde_%ds_m" % seconds] = position_error[:, point_count - 1]
    return result


def _summarize_metrics(sample_metrics, positions=None):
    if positions is None:
        positions = np.arange(len(next(iter(sample_metrics.values()))))
    positions = np.asarray(positions, dtype=np.int64)
    result = {"samples": int(len(positions))}
    for name, values in sample_metrics.items():
        selected = np.asarray(values)[positions]
        finite = selected[np.isfinite(selected)]
        result[name] = float(finite.mean()) if len(finite) else None
        if name == "trajectory_offroad":
            result["road_geometry_samples"] = int(len(finite))
    return result


def _horizon_metric_rows(model_name, scope_type, scope_name, sample_metrics, positions):
    """Return long-form 1s/2s/5s ADE/FDE rows for easy reading in CSV."""
    positions = np.asarray(positions, dtype=np.int64)
    rows = []
    for seconds in (1, 2, 5):
        ade_name = "ade_%ds_m" % seconds
        fde_name = "fde_%ds_m" % seconds
        if ade_name not in sample_metrics or fde_name not in sample_metrics:
            continue
        ade_values = np.asarray(sample_metrics[ade_name])[positions]
        fde_values = np.asarray(sample_metrics[fde_name])[positions]
        ade_finite = ade_values[np.isfinite(ade_values)]
        fde_finite = fde_values[np.isfinite(fde_values)]
        rows.append({
            "model": model_name,
            "scope_type": scope_type,
            "scope": scope_name,
            "horizon_s": seconds,
            "samples": int(min(len(ade_finite), len(fde_finite))),
            "ade_m": float(ade_finite.mean()) if len(ade_finite) else None,
            "fde_m": float(fde_finite.mean()) if len(fde_finite) else None,
        })
    return rows


def _constant_velocity_prediction(dataset, indices):
    target = dataset.arrays["trajectory_actions"][indices]
    speeds = dataset.arrays["observations"][indices, 0]
    times = np.arange(1, dataset.action_shape[0] + 1, dtype=np.float32)
    times /= float(dataset.metadata["config"]["decision_hz"])
    prediction = np.zeros_like(target)
    prediction[:, :, 0] = speeds[:, None] * times[None, :]
    prediction[:, :, 2] = speeds[:, None]
    return prediction


def _mean_trajectory_prediction(dataset, indices):
    train = dataset.indices("train")
    if not len(train):
        raise ValueError("Evaluation dataset has no base train split for mean trajectory baseline")
    mean_action = dataset.arrays["trajectory_actions"][train].mean(axis=0)
    return np.broadcast_to(mean_action, (len(indices),) + mean_action.shape).copy()


def classify_test_scenes(observations, target, danger_distance=2.0):
    """Create mutually exclusive motion scenes plus obstacle-context masks."""
    observations = np.asarray(observations)
    target = np.asarray(target)
    current_speed = observations[:, 0]
    final_speed = target[:, -1, 2]
    final_xy = target[:, -1, :2]
    travel = np.linalg.norm(final_xy, axis=1)
    direction = np.abs(np.arctan2(final_xy[:, 1], np.maximum(np.abs(final_xy[:, 0]), 1e-4)))
    stationary = (travel < 0.20) | (
        (np.abs(current_speed) < 0.15) & (np.max(np.abs(target[:, :, 2]), axis=1) < 0.15))
    reverse = (~stationary) & ((current_speed < -0.10) | (final_xy[:, 0] < -0.20))
    turning = (~stationary) & (~reverse) & (
        (direction >= np.deg2rad(10.0)) | (np.abs(final_xy[:, 1]) >= 0.30))
    speed_delta = final_speed - current_speed
    braking = (~stationary) & (~reverse) & (~turning) & (speed_delta <= -0.30)
    accelerating = (~stationary) & (~reverse) & (~turning) & (speed_delta >= 0.30)
    straight = ~(stationary | reverse | turning | braking | accelerating)

    obstacles = observations[:, OBSTACLE_SLICE].reshape(
        len(observations), OBSTACLE_COUNT, OBSTACLE_FEATURE_COUNT)
    valid = obstacles[:, :, OBSTACLE_FEATURE_COUNT - 1] > 0.5
    distances = np.linalg.norm(obstacles[:, :, :2], axis=2)
    near_obstacle = np.any(valid & (distances <= danger_distance), axis=1)
    return {
        "motion:stationary": stationary,
        "motion:reverse": reverse,
        "motion:turning": turning,
        "motion:braking": braking,
        "motion:accelerating": accelerating,
        "motion:straight": straight,
        "context:near_obstacle": near_obstacle,
        "context:no_near_obstacle": ~near_obstacle,
    }


def _simulation_diagnostics(dataset, indices, predictions, vehicle_model_path, max_samples):
    if max_samples <= 0:
        return {"samples": 0, "note": "simulation diagnostics disabled"}
    with open(vehicle_model_path, encoding="utf-8") as handle:
        vehicle_data = json.load(handle)
    params = VehicleModelParams(**vehicle_data["parameters"])
    model = BicycleModel(params, dt=0.02)
    tracker = TrajectoryTracker(wheelbase=params.wheelbase)
    env = VehicleTrajectoryEnv(dataset, model, tracker, split="test")
    count = min(int(max_samples), len(indices))
    positions = np.linspace(0, len(indices) - 1, count, dtype=np.int64)
    rewards, offroad, collision, uncertainty = [], [], [], []
    steering, braking, progress = [], [], []
    for position in positions:
        env._cursor = int(indices[position])
        env.tracker.reset()
        _, reward, _, _, info = env.step(predictions[position])
        rewards.append(reward)
        offroad.append(float(info["offroad"]))
        collision.append(float(info["collision"]))
        uncertainty.append(float(info["model_uncertainty"]))
        controls = np.asarray(info["tracking_controls"])
        simulated = np.asarray(info["simulated_trajectory"])
        if len(controls):
            steering.extend(np.abs(controls[:, 1]).tolist())
            braking.extend(controls[:, 2].tolist())
        progress.append(float(simulated[-1, 0]))
    return {
        "samples": count,
        "mean_reward": float(np.mean(rewards)),
        "offroad_rate": float(np.mean(offroad)),
        "collision_rate": float(np.mean(collision)),
        "mean_model_uncertainty": float(np.mean(uncertainty)),
        "mean_abs_steer_rad": float(np.mean(steering)) if steering else 0.0,
        "mean_brake": float(np.mean(braking)) if braking else 0.0,
        "mean_0_2s_progress_m": float(np.mean(progress)),
        "note": "Logged-context 0.2 s diagnostic; not a full closed-loop safety result.",
    }


def evaluate_models(dataset, checkpoints, split="test", device="auto", batch_size=512,
                    vehicle_model_path="artifacts/vehicle_model.json", simulation_samples=1000):
    from .training import resolve_device

    device = resolve_device(device)
    indices = dataset.indices(split)
    if not len(indices):
        raise ValueError("Dataset split '%s' is empty" % split)
    observations = dataset.arrays["observations"][indices]
    target = dataset.arrays.get("trajectory_xy_actions", dataset.arrays["trajectory_actions"])[indices]
    recording_ids = np.asarray(dataset.arrays.get(
        "recording_ids",
        np.full(len(dataset), dataset.metadata.get("recording_id", "unknown"))))[indices]
    episode_ids = np.asarray(dataset.arrays["episode_ids"])[indices]
    reward_config = RewardConfig.from_dict(dataset.metadata.get("reward_config", {}))
    scene_masks = classify_test_scenes(
        observations, target, danger_distance=reward_config.danger_distance)
    report = {
        "dataset": {
            "split": split,
            "samples": int(len(indices)),
            "observation_dim": dataset.observation_dim,
            "action_shape": list(dataset.action_shape),
            "recording_counts": {
                str(value): int(np.sum(recording_ids == value))
                for value in np.unique(recording_ids)
            },
            "evaluation_extension": dataset.metadata.get("evaluation_extension"),
        },
        "device": str(device),
        "metric_definitions_zh": METRIC_DEFINITIONS_ZH,
        "models": {},
        "baselines": {},
        "scene_definitions": {
            "motion": "exclusive: stationary, reverse, turning, braking, accelerating, straight",
            "stationary": "travel < 0.20 m or current/future speed < 0.15 m/s",
            "turning": "absolute final direction >= 10 degrees or lateral travel >= 0.30 m",
            "accelerating_braking": "final speed differs from current speed by at least 0.30 m/s",
            "near_obstacle": "a valid logged obstacle is within danger_distance",
            "danger_distance_m": reward_config.danger_distance,
        },
    }
    summary_rows, episode_rows, scene_rows, horizon_rows = [], [], [], []

    predictions_by_name = {
        "constant_velocity": _constant_velocity_prediction(dataset, indices),
        "mean_trajectory": _mean_trajectory_prediction(dataset, indices),
    }
    model_information = {}
    scales = {}
    for name, path in checkpoints.items():
        prediction, scale, information = _predict_checkpoint(
            path, observations, dataset.action_shape, device, batch_size)
        predictions_by_name[name] = prediction
        scales[name] = scale
        model_information[name] = information

    default_scale = np.asarray(dataset.metadata["action_scale"], dtype=np.float32)
    for name, prediction in predictions_by_name.items():
        scale = scales.get(name, default_scale)
        decision_hz = float(dataset.metadata.get("config", {}).get("decision_hz", 10.0))
        prediction_xy = _actions_to_metric_xy(prediction, observations, dataset.metadata)
        action_target = dataset.arrays["trajectory_actions"][indices]
        action_difference = (prediction - action_target) / np.maximum(scale, 1e-6)
        action_ood_mse = np.mean(action_difference ** 2, axis=(1, 2))
        sample_metrics = _sample_metric_arrays(
            prediction_xy, target, observations, scale, reward_config,
            decision_hz=decision_hz, action_ood_mse=action_ood_mse)
        scopes = {"all_test": np.arange(len(indices))}
        for recording_id in np.unique(recording_ids):
            scopes["recording:%s" % recording_id] = np.where(recording_ids == recording_id)[0]
        scope_results = {}
        for scope, positions in scopes.items():
            metrics = _summarize_metrics(sample_metrics, positions)
            scope_results[scope] = metrics
            summary_rows.append({"model": name, "scope": scope, **metrics})
            horizon_rows.extend(_horizon_metric_rows(
                name, "summary", scope, sample_metrics, positions))
        for episode_id in np.unique(episode_ids):
            positions = np.where(episode_ids == episode_id)[0]
            metrics = _summarize_metrics(sample_metrics, positions)
            episode_rows.append({
                "model": name,
                "recording_id": str(recording_ids[positions[0]]),
                "episode_id": int(episode_id),
                **metrics,
            })
            horizon_rows.extend(_horizon_metric_rows(
                name, "episode", str(int(episode_id)), sample_metrics, positions))
        scene_results = {}
        for scene, mask in scene_masks.items():
            positions = np.where(mask)[0]
            if not len(positions):
                continue
            metrics = _summarize_metrics(sample_metrics, positions)
            scene_results[scene] = metrics
            scene_rows.append({"model": name, "scene": scene, **metrics})
            horizon_rows.extend(_horizon_metric_rows(
                name, "scene", scene, sample_metrics, positions))
        if name in checkpoints:
            report["models"][name] = {
                "checkpoint": model_information[name],
                "metrics": scope_results,
                "scene_metrics": scene_results,
                "simulation": _simulation_diagnostics(
                    dataset, indices, prediction_xy, vehicle_model_path, simulation_samples),
            }
        else:
            report["baselines"][name] = {
                "metrics": scope_results,
                "scene_metrics": scene_results,
            }
    return (report, pd.DataFrame(summary_rows), pd.DataFrame(episode_rows),
            pd.DataFrame(scene_rows), pd.DataFrame(horizon_rows))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate trajectory checkpoints on held-out logs and short model diagnostics")
    parser.add_argument("dataset")
    parser.add_argument("--bc")
    parser.add_argument("--td3bc")
    parser.add_argument("--iql")
    parser.add_argument("--split", default="test", choices=["train", "validation", "test"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--vehicle-model", default="artifacts/vehicle_model.json")
    parser.add_argument("--simulation-samples", type=int, default=1000)
    parser.add_argument("--output-dir", default="artifacts/evaluation/results")
    args = parser.parse_args(argv)
    checkpoints = {
        name: path for name, path in (
            ("bc", args.bc), ("td3bc", args.td3bc), ("iql", args.iql)) if path
    }
    if not checkpoints:
        raise SystemExit("Specify at least one checkpoint: --bc, --td3bc, or --iql")
    dataset = VehicleOfflineDataset.load(args.dataset)
    report, summary, episodes, scenes, horizons = evaluate_models(
        dataset, checkpoints, split=args.split, device=args.device,
        batch_size=args.batch_size, vehicle_model_path=args.vehicle_model,
        simulation_samples=args.simulation_samples)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with open(output / "evaluation.json", "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    with open(output / "metric_definitions_zh.json", "w", encoding="utf-8") as handle:
        json.dump(METRIC_DEFINITIONS_ZH, handle, indent=2, ensure_ascii=False)
    summary.to_csv(output / "summary.csv", index=False)
    episodes.to_csv(output / "episode_metrics.csv", index=False)
    scenes.to_csv(output / "scene_metrics.csv", index=False)
    horizons.to_csv(output / "horizon_metrics.csv", index=False)
    print(summary.to_string(index=False))
    print("\nhorizon metrics:\n%s" % horizons.to_string(index=False))
    print("\nscene metrics:\n%s" % scenes.to_string(index=False))
    print("saved=%s" % output)


if __name__ == "__main__":
    main()
