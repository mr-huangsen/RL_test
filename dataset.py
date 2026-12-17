# 【V9.1 2026-12-17】公共样本池独立保存BC、逐对象预测、RL有效性。无效奖励为NaN。
# 【历史修改：2026-11-04】奖励采用方式A：单帧基础项+未来8秒轨迹质量，next仍是下一记录。
# 真实未来道路/障碍物只给reward标签，不加入observation；动态预测头仍为3秒。
# 每段在GPU上批量算占用、插值和滚动窗口，避免逐样本重复80次；支持reward_device/reward_batch_size。
# V9.1改为逐对象判定，不能可靠评分的窗口只禁用RL，详见tracking.py。
# 旧单帧调用注释保留；本修改不改变网络输入、BC标签或原有next/终止/gamma定义。
# 【历史修改：2026-10-27】
# 仅补齐新reward的辅助输入：加速度、局部道路多边形、当前全部动静态障碍物OBB。
# 这些量不加入observation，不改4283维特征、标签、清洗或划分；车身配置随新数据保存。
# 原始CSV和既有NPZ不变；只有重新生成的数据才使用新版reward。
# 【这个文件是做什么的】
# 这是项目的数据加工核心：读取 egocar、mapinfo、obstacle、taskinfo 四类 CSV，
# 按时间对齐，按完整驾驶任务划分 episode，再制作 BC、TD3+BC 和 IQL 使用的数据。
#
# 【当前版本是 v9 多任务数据：4283维，删除任务/天气/距离输入，增加近反向清洗】
# 当前训练架构是“共享 ObservationEncoder + 两个任务头”：
#   1. planning_head：输出自车未来 8 秒中心线曲线坐标 s/l/v 规划路径。
#   2. obstacle_head：输出动态障碍物未来 3 秒预测路径。
# 所以数据里会同时保存自车规划标签和动态障碍物预测标签。
# 但是注意：强化学习里的 action 只代表自车规划路径，不包含障碍物预测。
# 障碍物预测只是辅助监督任务，不是车辆要执行的动作。
#
# 【四类 CSV 分别是什么】
# egocar：自车状态，包括 x、y、yaw、v、a、steer、control_speed 等。
#         其中 v 是自车沿车头方向的速度，已经是自车自身坐标含义，不再旋转。
# mapinfo：道路和车道信息，包括中心线、左右边界、相邻车道、限速、车道偏差等。
# obstacle：障碍物信息，原始 center_x/center_y/vel_x/vel_y/heading 是全局坐标表达。
#           本文件会把障碍物位置、速度、航向都转成相对自车的表达。
# taskinfo：任务状态，目前新数据包只有 is_task_run 和 is_task_finish。
#
# 【道路数据怎样处理】
# mapinfo 提供完整的中心线、左右边界、相邻车道和自由空间多边形，格式类似：
#     x1:y1|x2:y2|x3:y3
# 本文件会把字符串解析成道路点，将全局地图坐标转换到当前自车坐标系，
# 再沿每条折线等距离重采样为 32 个点。
# 每个道路点现在有 7 个数字：
#     [relative_x, relative_y, delta_x, delta_y, frenet_s, frenet_l, valid_mask]
# relative_x/relative_y：道路点在自车坐标系下的位置。
# delta_x/delta_y：当前点减去前一个点，告诉模型道路往哪个方向延伸。
# frenet_s/frenet_l：道路点投影到当前中心线后的前后位置和左右偏移。
# valid_mask：1 表示真实点，0 表示补零点。
# 不存在的折线全部补 0，并把 valid_mask 设为 0。
#
# 【障碍物数据怎样处理】
# obs_type == 5：表示未知类型，按静态障碍物处理。
# obs_type != 5：按动态障碍物处理，会按相同 obs_id 保留过去 2 秒历史。
# 当前决策频率是 10Hz，所以：
#   动态障碍物历史 2 秒 = 20 帧。
#   动态障碍物预测 3 秒 = 30 个未来点。
# 静态障碍物最多保留 10 个，动态障碍物最多保留 8 个。
# 障碍物原始位置和速度来自全局坐标，编码前会转到自车坐标/相对速度。
# 障碍物 heading 也会先减去 ego.yaw，再用 cos/sin 编码。
#
# 【数据清洗怎样做】
# 如果一个任务结束前 2 分钟内出现倒车，通常说明行车任务末尾混进了泊车/倒车。
# 当前不会修改原始 CSV，只在构建 NPZ 时把这 2 分钟尾部样本跳过。
# 另外，生成自车 s/l/v 标签时，如果未来 8 秒轨迹投影到当前中心线后，
# 任意点的 |l| 大于 DatasetConfig.max_abs_lateral_offset_m，默认 3 米，
# 说明这段未来轨迹离当前中心线太远，当前中心线不是合适参考线，也会跳过。
#
# 【长 episode 怎样切】
# 真实采集时，有些任务会特别长。如果不切，train/validation/test 只有几个大 episode，
# 验证 loss 会因为“考试卷子太少”而大幅波动。
# 当前构建数据集时，会先按完整任务得到原始 episode，再把超过 max_episode_seconds 的
# 长 episode 切成多个短 episode。默认 60 秒一段，中间丢掉 10 秒安全间隔。
# 切段发生在生成未来 8 秒规划标签之前，所以某段的未来轨迹不会跨到下一段。
# 另外，每段最后不足 8 秒的样本不会拿来训练，因为这些样本没有完整未来轨迹。
# 这样宁可少用一点数据，也不要给模型喂“重复段尾点”的假标签。
#
# 【一条训练数据是什么】
# 一条样本也叫 transition（状态转移），包含：
#     observation
#     next_observation
#     trajectory_actions
#     dynamic_obstacle_actions
#     dynamic_obstacle_action_masks
#     reward
#     terminal / timeout
#
# trajectory_actions：自车未来 8 秒规划路径。
#   shape = [80, 3]
#   每个点是 [s, l, target_speed]。
#   s/l 是基于当前中心线的曲线坐标，不是全局地图坐标，也不是自车 x/y 坐标。
#   这 240 个数字才是 TD3+BC / IQL 的 RL action。
#
# trajectory_xy_actions：同一条专家轨迹的自车坐标 [relative_x, relative_y, target_speed]。
#   它不作为训练 action，只用于 ADE/FDE、画图和检查 s/l 转回 x/y 后是否正确。
#
# dynamic_obstacle_actions：动态障碍物未来 3 秒真实轨迹标签。
#   shape = [8, 30, 2]
#   最多 8 个动态障碍物，每个 30 个未来点，每点 [relative_x, relative_y]。
#   它只训练 obstacle_head，不作为 RL action。
#
# dynamic_obstacle_action_masks：动态障碍物预测标签的有效掩码。
#   mask=1 表示这个障碍物这个未来点有真实标签。
#   mask=0 表示没有这个障碍物或未来标签缺失，loss 里会忽略。
#
# 【当前 observation 的数字】
# 详细位置统一定义在 feature_layout.py。当前 layout version = 9：
# v8 把道路状态字段贴到对应道路 token，不再全部塞进 ROAD_META_FEATURES。
#   自车特征：9（运动3维、局部位姿及Frenet位置6维）
#     speed、acceleration、steer、x、y、yaw_cos、yaw_sin、frenet_s、frenet_l
#     自车局部位姿固定为x=0、y=0、yaw_cos=1、yaw_sin=0。
#     最后两个量：把当前自车原点(0,0)投影到本帧重采样中心线，和规划标签同一把尺子。
#   任务状态不输入网络，原始任务表仍用于episode和倒车清洗。
#   道路全局状态标量：1，即traffic_light_status，不包含weather。
#   道路条件标量：13
#     is_in_freespace、当前道路状态、左邻道状态、右邻道状态
#   道路折线：10 条 × 32 点 × 7 = 2240
#     每点是 relative_x、relative_y、delta_x、delta_y、frenet_s、frenet_l、valid_mask
#   静态障碍物连续特征：10 个 × 9 = 90，不含速度或distance_to_ego
#     类型不再混在连续特征里，而是放到 static_obstacle_types 独立 slice。
#   静态障碍物类型：10
#   动态障碍物历史连续特征：8 个 × 20 帧 × 11 = 1760，不含distance_to_ego
#   动态障碍物历史类型：8 个 × 20 帧 = 160
#   合计：9 + 1 + 13 + 2240 + 90 + 10 + 1760 + 160 = 4283
#
# 【归一化的重要规则】
# 连续数值只使用训练集计算 mean/std。验证集和测试集不能参与统计。
# 道路点、静态障碍物、动态障碍物历史里的 valid_mask 必须保持原始 0/1，不能归一化。
# 否则模型会把补零点误认为真实道路点或真实障碍物。
#
# 【表头兼容说明】
# 现在新采集包 mapinfo 表头已经修复，正常字段是：
#     current_lane_record_valid, backward_distance
# 代码仍保留旧坏表头兼容。如果遇到：
#     current_lane_record_validbackward_distance
# 会在内存中拆成两个字段，不会修改原始 CSV。
#
# 【怎么使用】
# 不要直接运行本文件。请执行：
# cd ~/workspace/RL && source .venv/bin/activate
# vehicle-build-dataset --data-dir data --recording-id 20260814143036 \
#   --output artifacts/vehicle_offline_multitask_v9.npz
# 原始CSV保持只读，必须重建v9数据；不覆盖或混用v8及更早NPZ/模型。
# 近反向清洗：当前帧|角差|>=160度或未来8秒经过该帧，整样本排除，不拼接时间轴。

import copy
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DatasetConfig, RewardConfig, VehicleFootprintConfig
from .tracking import link_observations
from collections import Counter
from .feature_layout import (
    DYNAMIC_OBSTACLE_COUNT,
    DYNAMIC_OBSTACLE_FEATURE_COUNT,
    DYNAMIC_OBSTACLE_FUTURE_STEPS,
    DYNAMIC_OBSTACLE_HISTORY_STEPS,
    OBSERVATION_DIM,
    OBSTACLE_COUNT,
    OBSTACLE_FEATURE_COUNT,
    PRESERVE_UNNORMALIZED_INDICES,
    ROAD_CONDITION_FEATURES,
    ROAD_META_FEATURES,
    ROAD_POINT_FEATURE_COUNT,
    ROAD_POINTS_PER_POLYLINE,
    ROAD_POLYLINE_NAMES,
    STATIC_OBSTACLE_COUNT,
    STATIC_OBSTACLE_FEATURE_COUNT,
    STATIC_OBSTACLE_TYPE_SLICE,
    DYNAMIC_OBSTACLE_TYPE_SLICE,
    observation_layout_metadata,
)
from .geometry import global_to_ego, point_in_polygon, wrap_angle, xy_to_frenet
# from .rewards import compute_reward  # 旧逐样本单帧调用停用，下面改为GPU批处理。
from .normalization import observation_normalization_statistics, NORMALIZATION_REVISION


RECORDING_SUFFIXES = ("egocar", "mapinfo", "obstacle", "taskinfo")


class _ProgressBar:
    """Small stderr progress bar used while building large CSV datasets.

    不额外依赖 tqdm，避免服务器还要安装新库。
    进度条只负责告诉人“程序还在干活”，不改变任何训练数据内容。
    """

    def __init__(self, total, label, width=30):
        self.total = int(total)
        self.label = str(label)
        self.width = int(width)
        self.current = 0
        self._last_drawn = None
        if self.total > 0:
            self._draw()

    def update(self, step=1):
        if self.total <= 0:
            return
        self.current = min(self.total, self.current + int(step))
        bucket = int(self.current * 100 / self.total)
        if bucket != self._last_drawn or self.current == self.total:
            self._draw()

    def close(self):
        if self.total > 0:
            self.current = self.total
            self._draw()
            sys.stderr.write("\n")
            sys.stderr.flush()

    def _draw(self):
        fraction = 0.0 if self.total <= 0 else self.current / self.total
        filled = int(round(self.width * fraction))
        bar = "#" * filled + "." * (self.width - filled)
        message = "\r%s [%s] %d/%d (%5.1f%%)" % (
            self.label, bar, self.current, self.total, fraction * 100.0)
        sys.stderr.write(message)
        sys.stderr.flush()
        self._last_drawn = int(fraction * 100)


def _split_episode_records(records, completed, config):
    """Split one long aligned episode into shorter complete training episodes.

    records 已经是按 decision_hz 抽好的 10Hz 数据点。
    这里切段后，再生成未来 8 秒轨迹标签，所以标签不会跨段。

    返回值是若干个 (records, completed)：
    - 中间切出来的段 completed=False，因为它们不是任务真正结束；
    - 只有原始 episode 的最后一段，才继承原始 completed。
    """
    if not records:
        return []
    max_records = int(round(float(config.max_episode_seconds) * float(config.decision_hz)))
    gap_records = int(round(float(config.episode_split_gap_seconds) * float(config.decision_hz)))
    if max_records <= 0 or len(records) <= max_records:
        return [(records, completed)]

    # 每段至少要比未来规划 horizon 多一点，否则尾部会有大量“重复最后点”的标签。
    minimum_records = int(config.num_waypoints) + 2
    if max_records < minimum_records:
        raise ValueError(
            "max_episode_seconds is too small: needs at least %.1f seconds for %d waypoints at %.1fHz"
            % (minimum_records / float(config.decision_hz),
               int(config.num_waypoints), float(config.decision_hz)))

    pieces = []
    start = 0
    while start < len(records):
        end = min(start + max_records, len(records))
        piece = records[start:end]
        if len(piece) >= minimum_records:
            piece_completed = bool(completed and end >= len(records))
            pieces.append((piece, piece_completed))
        if end >= len(records):
            break
        start = end + max(0, gap_records)
    return pieces


def discover_recording_ids(data_dir):
    """Return recording prefixes that have all four required CSV files."""
    data_dir = Path(data_dir)
    candidates = {}
    for suffix in RECORDING_SUFFIXES:
        marker = "_%s.csv" % suffix
        for path in data_dir.glob("*%s" % marker):
            recording_id = path.name[:-len(marker)]
            candidates.setdefault(recording_id, set()).add(suffix)
    return sorted(
        recording_id for recording_id, suffixes in candidates.items()
        if suffixes == set(RECORDING_SUFFIXES)
    )


def _resolve_recording_id(data_dir, recording_id=None):
    available = discover_recording_ids(data_dir)
    if recording_id is not None:
        if recording_id not in available:
            raise FileNotFoundError(
                "Recording '%s' is incomplete or missing in %s. Available: %s"
                % (recording_id, data_dir, available))
        return recording_id
    if not available:
        raise FileNotFoundError("No complete recording found in %s" % data_dir)
    if len(available) > 1:
        raise ValueError(
            "Multiple recordings found in %s: %s. Specify recording_id explicitly."
            % (data_dir, available))
    return available[0]


def _load_csv(data_dir, suffix, recording_id):
    path = Path(data_dir) / ("%s_%s.csv" % (recording_id, suffix))
    if not path.exists():
        raise FileNotFoundError("Required CSV does not exist: %s" % path)
    if suffix == "mapinfo":
        # 现在新采集包表头已修复，正常情况直接 pd.read_csv。
        # 这里仍保留旧坏表头兼容：如果遇到 current_lane_record_validbackward_distance，
        # 就在内存中拆成 current_lane_record_valid + backward_distance，不修改原始 CSV。
        frame = pd.read_csv(str(path))
        if "current_lane_record_validbackward_distance" in frame.columns:
            with open(path, newline="", encoding="utf-8") as handle:
                rows = list(csv.reader(handle))
            if not rows:
                raise ValueError("Empty CSV: %s" % path)
            fixed_header = []
            for name in rows[0]:
                if name == "current_lane_record_validbackward_distance":
                    fixed_header.extend(["current_lane_record_valid", "backward_distance"])
                else:
                    fixed_header.append(name)
            records = []
            for row in rows[1:]:
                if len(row) < len(fixed_header):
                    row = row + [""] * (len(fixed_header) - len(row))
                elif len(row) > len(fixed_header):
                    row = row[:len(fixed_header)]
                records.append(row)
            frame = pd.DataFrame(records, columns=fixed_header)
    else:
        frame = pd.read_csv(str(path))
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    if suffix == "egocar":
        if "vx" not in frame.columns and "v" in frame.columns:
            frame["vx"] = frame["v"]
        if "acceleration" not in frame.columns and "a" in frame.columns:
            frame["acceleration"] = frame["a"]
    if suffix == "mapinfo":
        # v8 中 mapinfo 的字段分三类使用：
        # - lane_deviation 仅供奖励计算；ego pose 的 s/l 从道路几何计算；
        # - v9仅traffic_light_status进入ROAD_META_FEATURES，weather不输入网络；
        # - 其他道路状态进入 ROAD_CONDITION_FEATURES，后面由模型加到对应 road token。
        # 这里只负责在字段缺失时给出安全默认值，不修改原始 CSV。
        required_map_fields = set(ROAD_META_FEATURES) | set(ROAD_CONDITION_FEATURES) | {"lane_deviation"}
        for name in required_map_fields:
            if name not in frame.columns:
                frame[name] = 0.0
    if suffix == "taskinfo":
        if "task_status" not in frame.columns:
            frame["task_status"] = ""
    return frame.sort_values("timestamp").reset_index(drop=True)

def _number(row, name, default=0.0):
    """Read one numeric CSV cell safely; empty/NaN cells become the supplied default."""
    value = row.get(name, default)
    try:
        value = float(value)
    except (TypeError, ValueError):
        return float(default)
    return value if np.isfinite(value) else float(default)


def _parse_polyline(value):
    """Turn 'x1:y1|x2:y2' into a finite float array with shape [point_count, 2]."""
    if not isinstance(value, str) or not value.strip():
        return np.empty((0, 2), dtype=np.float64)
    points = []
    for item in value.split("|"):
        pair = item.strip().split(":")
        if len(pair) != 2:
            continue
        try:
            point = (float(pair[0]), float(pair[1]))
        except ValueError:
            continue
        if np.isfinite(point).all():
            points.append(point)
    return np.asarray(points, dtype=np.float64).reshape(-1, 2)


def _resample_polyline(points, point_count=ROAD_POINTS_PER_POLYLINE, closed=False):
    """Resample a variable-length global polyline to a fixed number of ordered points."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(points) == 0:
        return np.empty((0, 2), dtype=np.float64)
    if len(points) > 1:
        keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-8]
        points = points[keep]
    if closed and len(points) > 2 and not np.allclose(points[0], points[-1]):
        points = np.vstack([points, points[0]])
    if len(points) == 1:
        return np.repeat(points, point_count, axis=0)
    segment_length = np.linalg.norm(np.diff(points, axis=0), axis=1)
    distance = np.r_[0.0, np.cumsum(segment_length)]
    if distance[-1] <= 1e-8:
        return np.repeat(points[:1], point_count, axis=0)
    targets = np.linspace(0.0, distance[-1], point_count)
    return np.column_stack([
        np.interp(targets, distance, points[:, 0]),
        np.interp(targets, distance, points[:, 1]),
    ])


def _road_features(ego, road):
    """Build road metadata, road conditions and ten ego-coordinate polylines.

    每个道路点是 [车身x, 车身y, dx, dy, s, l, mask]。
    x/y/dx/dy 让模型看到真实几何形状；s/l 让模型知道这个点沿道路前后和左右偏移。
    v8 里，道路状态字段不再混进 ROAD_META_FEATURES，而是单独返回 road_conditions。
    """
    metadata = np.asarray([_number(road, name) for name in ROAD_META_FEATURES], dtype=np.float32)
    conditions = np.asarray([_number(road, name) for name in ROAD_CONDITION_FEATURES], dtype=np.float32)
    encoded_lines = []
    local_lines = {}
    centerline_points = _parse_polyline(road.get("centerline_points"))
    sampled_centerline = _resample_polyline(centerline_points, ROAD_POINTS_PER_POLYLINE, closed=False)
    centerline_local = (
        global_to_ego(sampled_centerline, ego.x, ego.y, ego.yaw).astype(np.float32)
        if len(sampled_centerline)
        else np.empty((0, 2), dtype=np.float32)
    )
    for name in ROAD_POLYLINE_NAMES:
        points = _parse_polyline(road.get(name))
        sampled = _resample_polyline(
            points, ROAD_POINTS_PER_POLYLINE, closed=(name == "freespace_polygon"))
        encoded = np.zeros((ROAD_POINTS_PER_POLYLINE, ROAD_POINT_FEATURE_COUNT), dtype=np.float32)
        if len(sampled):
            local = global_to_ego(sampled, ego.x, ego.y, ego.yaw).astype(np.float32)
            delta = np.zeros_like(local)
            delta[1:] = local[1:] - local[:-1]
            frenet = np.zeros_like(local, dtype=np.float32)
            if len(centerline_local) >= 2:
                try:
                    frenet = xy_to_frenet(local, centerline_local).astype(np.float32)
                except ValueError:
                    frenet = np.zeros_like(local, dtype=np.float32)
            encoded[:, :2] = local
            encoded[:, 2:4] = delta
            encoded[:, 4:6] = frenet
            encoded[:, 6] = 1.0
            local_lines[name] = local
        else:
            local_lines[name] = np.empty((0, 2), dtype=np.float32)
        encoded_lines.append(encoded)
    return metadata, conditions, np.stack(encoded_lines), local_lines


def _centerline_coverage_rejection(centerline, road, config):
    """返回剔除原因或None。s从中心线首点累计，使用和训练标签相同的重采样折线。

    检查1：abs(自车s-backward_distance)不能超过配置容差。
    检查2：最后点s（折线总长）不能小于backward+forward-允许短缺。
    只剔除训练样本，不从用于生成未来标签的时间序列中删点，避免8秒标签被拉长。
    """
    if not config.clean_centerline_coverage:
        return None
    backward = _number(road, "backward_distance", np.nan)
    forward = _number(road, "forward_distance", np.nan)
    line = np.asarray(centerline, dtype=np.float64)
    if (not np.isfinite([backward, forward]).all() or backward < 0 or forward < 0
            or line.ndim != 2 or line.shape[1] != 2 or len(line) < 2
            or not np.isfinite(line).all()):
        return "invalid_geometry_or_distance"
    try:
        ego_s = float(xy_to_frenet([[0.0, 0.0]], line)[0, 0])
    except ValueError:
        return "invalid_geometry_or_distance"
    last_s = float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
    if abs(ego_s - backward) > config.ego_s_backward_tolerance_m + 1e-6:
        return "ego_s_mismatch"
    if last_s + 1e-6 < backward + forward - config.centerline_forward_shortfall_tolerance_m:
        return "forward_coverage_shortfall"
    return None


def _opposite_heading_status(centerline, threshold_deg):
    """局部自车yaw为0：返回0正常、1近反向、2无法判断；沿s/l使用的最近线段判定。"""
    line = np.asarray(centerline, dtype=np.float64)
    if line.ndim != 2 or line.shape[1] != 2 or len(line) < 2 or not np.isfinite(line).all():
        return 2
    delta = np.diff(line, axis=0)
    length = np.linalg.norm(delta, axis=1)
    valid = length > 1e-6
    if not valid.any():
        return 2
    start, delta, length = line[:-1][valid], delta[valid], length[valid]
    unit = delta / length[:, None]
    along = np.clip((-start * unit).sum(axis=1), 0, length)
    projection = start + along[:, None] * unit
    best = int(np.argmin((projection ** 2).sum(axis=1)))
    difference = abs(float(np.degrees(wrap_angle(-np.arctan2(unit[best, 1], unit[best, 0])))))
    return int(difference + 1e-5 >= threshold_deg)


def _heading_window_reasons(times, statuses, horizon_ns):
    """在未删除帧的时间轴上标记窗口；不压缩时间、不跨原episode，右端点包含。"""
    times, statuses = np.asarray(times, dtype=np.int64), np.asarray(statuses)
    stop = np.searchsorted(times, times + horizon_ns, side="right")
    opposite = np.r_[0, np.cumsum(statuses == 1)]
    unknown = np.r_[0, np.cumsum(statuses == 2)]
    reasons = []
    for i, end in enumerate(stop):
        if statuses[i] == 1:
            reasons.append("current_opposite")
        elif unknown[end] - unknown[i] > 0:
            reasons.append("invalid_heading")
        elif opposite[end] - opposite[i + 1] > 0:
            reasons.append("future_opposite")
        else:
            reasons.append(None)
    return reasons


def _episode_intervals(task, final_timestamp):
    intervals = []
    active_start = None
    for row in task.itertuples(index=False):
        running = int(row.is_task_run) == 1
        status = getattr(row, "task_status", "")
        finished = int(row.is_task_finish) == 1 or str(status).lower() == "finish"
        if running and active_start is None:
            active_start = row.timestamp
        elif finished and active_start is not None:
            if row.timestamp > active_start:
                intervals.append((active_start, row.timestamp, True))
            active_start = None
    if active_start is not None and final_timestamp > active_start:
        intervals.append((active_start, final_timestamp, False))
    return intervals


def _previous_index(times_ns, timestamp_ns, tolerance_ns):
    index = int(np.searchsorted(times_ns, timestamp_ns, side="right") - 1)
    if index < 0 or timestamp_ns - times_ns[index] > tolerance_ns:
        return None
    return index


class _PreparedObstacleFrame:
    """单个时间戳的轻量缓存：原始记录、按距离排好的静态/动态列表和id索引。

    只缓存全局原始记录，不缓存局部坐标；局部坐标仍按每个样本的自车姿态重算。
    同id重复出现时，历史查询沿用原实现：取原始行顺序中的第一条。
    """
    def __init__(self, rows):
        self.rows = rows
        self.by_id = {}
        for row in rows:
            if np.isfinite(row.obs_id):
                self.by_id.setdefault(int(row.obs_id), row)
        def sorted_rows(static):
            selected = [r for r in rows if (float(r.obs_type) == 5.0) == static]
            # 与pandas默认升序quicksort相同；NaN距离仍放最后。
            distance = np.asarray([r.distance_to_ego for r in selected], dtype=float)
            finite_positions = np.flatnonzero(~np.isnan(distance))
            order = np.r_[finite_positions[np.argsort(distance[finite_positions], kind="quicksort")],
                          np.flatnonzero(np.isnan(distance))]
            return [selected[i] for i in order]
        self.static_rows = sorted_rows(True)
        self.dynamic_rows = sorted_rows(False)

    def __len__(self):
        return len(self.rows)


def _prepare_obstacle_groups(obstacle):
    """2026-09-09加速：整表一次itertuples，避免每行Series和成千上万份DataFrame。

    静态/动态排序也在这里一次完成；当前GPU训练和NPZ格式不受影响。
    """
    grouped = {}
    for row in obstacle.itertuples(index=False):
        if pd.isna(row.timestamp):
            continue  # 与groupby默认丢弃NaT一致。
        grouped.setdefault(pd.Timestamp(row.timestamp), []).append(row)
    return {timestamp: _PreparedObstacleFrame(rows) for timestamp, rows in grouped.items()}


def _build_obstacle_lookup(obstacle_groups):
    """Build timestamp -> obs_id -> row lookup so history/future prediction stays fast."""
    lookup = {}
    for timestamp, group in obstacle_groups.items():
        if isinstance(group, _PreparedObstacleFrame):
            lookup[pd.Timestamp(timestamp)] = group.by_id
            continue
        by_id = {}
        # 兼容导出工具等仍传DataFrame的调用方，同样避免iterrows构造Series。
        for row in group.itertuples(index=False):
            by_id.setdefault(int(row.obs_id), row)
        lookup[pd.Timestamp(timestamp)] = by_id
    return lookup


def _lookup_dynamic_obstacle(obstacle_lookup, timestamp_key, obstacle_id):
    row = obstacle_lookup.get(pd.Timestamp(timestamp_key), {}).get(int(obstacle_id))
    if row is None or float(row.obs_type) == 5.0:
        return None
    return row


def _task_features(task, timestamp):
    # 新 taskinfo.csv 只提供两个真实字段：is_task_run、is_task_finish。
    # 不再把旧版 lane_id_count 补 0 送进网络。
    known = task[task["timestamp"] <= timestamp]
    if known.empty:
        return np.zeros(2, dtype=np.float32)
    row = known.iloc[-1]
    return np.array([
        float(row.is_task_run),
        float(row.is_task_finish),
    ], dtype=np.float32)


def _ego_speed(ego):
    return float(getattr(ego, "vx", getattr(ego, "v", 0.0)))


def _ego_acceleration(ego):
    return float(getattr(ego, "acceleration", getattr(ego, "a", 0.0)))


def _clean_episode_end_for_reverse(segment, end, completed, config):
    """Drop the tail window when a completed episode ends with reverse driving.

    小学生版：如果任务快结束的 2 分钟里发现倒车，就认为这段可能是泊车，
    行车模型先不学它。原始 CSV 不改，只是构建训练 NPZ 时跳过这段。
    """
    if not (completed and bool(config.clean_reverse_before_finish)):
        return end, 0, False
    window = pd.Timedelta(seconds=float(config.clean_reverse_window_seconds))
    window_start = max(segment.timestamp.iloc[0], end - window)
    tail = segment[(segment.timestamp >= window_start) & (segment.timestamp <= end)]
    if tail.empty:
        return end, 0, False
    if not (tail["vx"].astype(float) < float(config.reverse_speed_threshold)).any():
        return end, 0, False
    kept_end = window_start
    removed = int((segment.timestamp >= window_start).sum())
    return kept_end, removed, True


def _single_obstacle_feature(row, ego, centerline=None, include_velocity=True):
    """v9动态11项、静态9项；距离仅供筛选，不进入网络。静态不读取速度。"""
    position = global_to_ego([[row.center_x, row.center_y]], ego.x, ego.y, ego.yaw)[0]
    frenet = np.zeros(2, dtype=np.float32)
    if centerline is not None:
        centerline = np.asarray(centerline, dtype=np.float32)
        if centerline.ndim == 2 and centerline.shape[1] == 2 and len(centerline) >= 2:
            try:
                frenet = xy_to_frenet(np.asarray([position], dtype=np.float32), centerline)[0]
            except ValueError:
                frenet = np.zeros(2, dtype=np.float32)
    velocity_features = []
    if include_velocity:
        c, s = np.cos(ego.yaw), np.sin(ego.yaw)
        ego_global_velocity = np.array([_ego_speed(ego) * c, _ego_speed(ego) * s])
        relative_global_velocity = np.array([row.vel_x, row.vel_y], dtype=np.float64) - ego_global_velocity
        rotation = np.array([[c, s], [-s, c]])
        velocity_features = relative_global_velocity.dot(rotation.T).tolist()
    heading = wrap_angle(float(row.heading) - float(ego.yaw))
    return np.asarray([
        position[0], position[1], *velocity_features,
        np.cos(heading), np.sin(heading), row.length, row.width,
        frenet[0], frenet[1], 1.0,
    ], dtype=np.float32)


def _obstacle_type(row):
    """Return raw obs_type for the embedding slice; invalid values become 0."""
    try:
        value = int(float(row.obs_type))
    except (TypeError, ValueError):
        return 0
    return max(value, 0)


def _obstacle_features_batch(rows, ego, centerline, include_velocity):
    """一次转换一批对象/历史记录，共用当前ego的旋转矩阵与中心线。

    单条原始记录仍可用于多个历史槽位，不能去重，否则会改变时间匹配语义。
    """
    width = DYNAMIC_OBSTACLE_FEATURE_COUNT if include_velocity else STATIC_OBSTACLE_FEATURE_COUNT
    if not rows:
        return np.empty((0, width), dtype=np.float32)
    position = global_to_ego([[r.center_x, r.center_y] for r in rows], ego.x, ego.y, ego.yaw)
    frenet = np.zeros((len(rows), 2), dtype=np.float64)
    if centerline is not None:
        line = np.asarray(centerline, dtype=np.float32)
        if line.ndim == 2 and line.shape[1] == 2 and len(line) >= 2:
            try:
                # 保留旧实现投影前转float32的数值约定。
                frenet = xy_to_frenet(position.astype(np.float32), line)
            except ValueError:
                pass
    columns = [position]
    if include_velocity:
        c, s = np.cos(ego.yaw), np.sin(ego.yaw)
        velocity = np.asarray([[r.vel_x, r.vel_y] for r in rows], dtype=np.float64)
        velocity -= [_ego_speed(ego) * c, _ego_speed(ego) * s]
        columns.append(velocity.dot(np.array([[c, s], [-s, c]]).T))
    heading = wrap_angle(np.asarray([r.heading for r in rows], dtype=np.float64) - float(ego.yaw))
    columns.extend([np.cos(heading)[:, None], np.sin(heading)[:, None],
                    np.asarray([[r.length, r.width] for r in rows]),
                    frenet, np.ones((len(rows), 1))])
    return np.concatenate(columns, axis=1).astype(np.float32)


def _static_obstacle_features(group, ego, max_obstacles, centerline=None):
    result = np.zeros((max_obstacles, STATIC_OBSTACLE_FEATURE_COUNT), dtype=np.float32)
    types = np.zeros((max_obstacles,), dtype=np.float32)
    if group is None or len(group) == 0:
        return result, types, np.inf
    if isinstance(group, _PreparedObstacleFrame):
        rows = group.static_rows[:max_obstacles]
    else:
        static = group[group["obs_type"].astype(float) == 5.0].sort_values("distance_to_ego").head(max_obstacles)
        rows = list(static.itertuples(index=False))
    if not rows:
        return result, types, np.inf
    result[:len(rows)] = _obstacle_features_batch(rows, ego, centerline, include_velocity=False)
    types[:len(rows)] = [_obstacle_type(row) for row in rows]
    distances = np.asarray([row.distance_to_ego for row in rows], dtype=float)
    return result, types, float(np.nanmin(distances)) if not np.isnan(distances).all() else np.nan


def _dynamic_obstacle_ids(group, max_dynamic_obstacles):
    if group is None or len(group) == 0:
        return []
    if isinstance(group, _PreparedObstacleFrame):
        if hasattr(group, "track_ids"):
            return group.track_ids[:max_dynamic_obstacles]
        return [int(row.obs_id) for row in group.dynamic_rows[:max_dynamic_obstacles]]
    dynamic = group[group["obs_type"].astype(float) != 5.0]
    dynamic = dynamic.sort_values("distance_to_ego").head(max_dynamic_obstacles)
    return [int(value) for value in dynamic["obs_id"].tolist()]


def _matched_obstacle_times(obstacle_group_times, targets, tolerance_ns):
    """整批匹配时间；仍取不晚于目标的最近帧，超时返回None。"""
    if len(obstacle_group_times) == 0:
        return [None] * len(targets)
    indices = np.searchsorted(obstacle_group_times, targets, side="right") - 1
    valid = (indices >= 0) & (targets - obstacle_group_times[np.maximum(indices, 0)] <= tolerance_ns)
    return [pd.Timestamp(obstacle_group_times[index]) if ok else None for index, ok in zip(indices, valid)]


def _dynamic_history_features(selected_ids, ego, timestamp_ns, obstacle_lookup, obstacle_group_times,
                              tolerance_ns, decision_ns, centerline=None):
    result = np.zeros((DYNAMIC_OBSTACLE_COUNT, DYNAMIC_OBSTACLE_HISTORY_STEPS,
                       DYNAMIC_OBSTACLE_FEATURE_COUNT), dtype=np.float32)
    types = np.zeros((DYNAMIC_OBSTACLE_COUNT, DYNAMIC_OBSTACLE_HISTORY_STEPS), dtype=np.float32)
    if len(selected_ids) == 0:
        return result, types
    targets = timestamp_ns - np.arange(DYNAMIC_OBSTACLE_HISTORY_STEPS - 1, -1, -1, dtype=np.int64) * decision_ns
    times = _matched_obstacle_times(obstacle_group_times, targets, tolerance_ns)
    slots, rows = [], []
    for object_index, obstacle_id in enumerate(selected_ids[:DYNAMIC_OBSTACLE_COUNT]):
        for history_index, key in enumerate(times):
            if key is None:
                continue
            row = _lookup_dynamic_obstacle(obstacle_lookup, key, obstacle_id)
            if row is not None:
                slots.append((object_index, history_index))
                rows.append(row)
    if rows:
        oi, hi = np.asarray(slots).T
        result[oi, hi] = _obstacle_features_batch(rows, ego, centerline, include_velocity=True)
        types[oi, hi] = [_obstacle_type(row) for row in rows]
    return result, types


def _dynamic_future_actions(selected_ids, ego, timestamp_ns, obstacle_lookup, obstacle_group_times,
                            tolerance_ns, decision_ns):
    actions = np.zeros((DYNAMIC_OBSTACLE_COUNT, DYNAMIC_OBSTACLE_FUTURE_STEPS, 2), dtype=np.float32)
    masks = np.zeros((DYNAMIC_OBSTACLE_COUNT, DYNAMIC_OBSTACLE_FUTURE_STEPS), dtype=np.float32)
    if len(selected_ids) == 0:
        return actions, masks
    targets = timestamp_ns + np.arange(1, DYNAMIC_OBSTACLE_FUTURE_STEPS + 1, dtype=np.int64) * decision_ns
    times = _matched_obstacle_times(obstacle_group_times, targets, tolerance_ns)
    slots, positions = [], []
    for object_index, obstacle_id in enumerate(selected_ids[:DYNAMIC_OBSTACLE_COUNT]):
        for future_index, key in enumerate(times):
            if key is None:
                continue
            row = _lookup_dynamic_obstacle(obstacle_lookup, key, obstacle_id)
            if row is not None:
                slots.append((object_index, future_index))
                positions.append((row.center_x, row.center_y))
    if positions:
        oi, fi = np.asarray(slots).T
        actions[oi, fi] = global_to_ego(positions, ego.x, ego.y, ego.yaw)
        masks[oi, fi] = 1.0
    return actions, masks


def _observation(ego, road, obstacles, task_features, max_obstacles, selected_dynamic_ids,
                 obstacle_lookup, obstacle_group_times, timestamp_ns, tolerance_ns, decision_ns):
    road_metadata, road_conditions, road_polylines, local_lines = _road_features(ego, road)
    centerline = local_lines.get("centerline_points")
    # 中心线已经转到当前车身坐标，自车就是(0,0)，不能再次用全局ego.x/y投影。
    # s 的零点在中心线首点，l 左正右负；使用与未来轨迹标签完全相同的折线。
    ego_sl = np.zeros(2, dtype=np.float32)
    if centerline is not None and len(centerline) >= 2:
        try:
            ego_sl = xy_to_frenet([[0.0, 0.0]], centerline)[0].astype(np.float32)
        except ValueError:
            # 无有效中心线时暂填零；后续 transition 构建仍会跳过无效参考线样本。
            pass
    ego_features = np.array([
        _ego_speed(ego), _ego_acceleration(ego), ego.steer,
        # 只替换网络位姿输入；原始ego全局位置/航向仍用于道路和障碍物转换。
        0.0, 0.0, 1.0, 0.0,
        ego_sl[0], ego_sl[1],
    ], dtype=np.float32)
    static_obstacles, static_obstacle_types, minimum_distance = _static_obstacle_features(
        obstacles, ego, max_obstacles, centerline)
    dynamic_history, dynamic_obstacle_types = _dynamic_history_features(
        selected_dynamic_ids, ego, timestamp_ns, obstacle_lookup, obstacle_group_times,
        tolerance_ns, decision_ns, centerline)
    observation = np.concatenate([
        ego_features,
        road_metadata,
        road_conditions,
        road_polylines.reshape(-1),
        static_obstacles.reshape(-1),
        static_obstacle_types.reshape(-1),
        dynamic_history.reshape(-1),
        dynamic_obstacle_types.reshape(-1),
    ]).astype(np.float32)
    if observation.shape != (OBSERVATION_DIM,):
        raise ValueError(
            "Observation layout mismatch: expected %d values, got %d"
            % (OBSERVATION_DIM, observation.size))
    return observation, minimum_distance, local_lines


def _row_aux(ego, road, local_lines, minimum_distance, collision_distance, obstacles=None, obstacles_valid=None):
    left = local_lines["left_boundary_points"]
    right = local_lines["right_boundary_points"]
    lane_polygon = (
        np.vstack([left, right[::-1]])
        if len(left) >= 2 and len(right) >= 2
        else np.empty((0, 2), dtype=np.float32)
    )
    rows = (obstacles.rows if isinstance(obstacles, _PreparedObstacleFrame)
            else list(obstacles.itertuples(index=False)) if obstacles is not None else [])
    obstacle_geometry = np.empty((0, 6), dtype=np.float64)
    if rows:
        xy = global_to_ego([[row.center_x, row.center_y] for row in rows], ego.x, ego.y, ego.yaw)
        yaw = np.asarray([row.heading for row in rows], dtype=np.float64) - float(ego.yaw)
        obstacle_geometry = np.column_stack((xy, np.cos(yaw), np.sin(yaw),
                                             [row.length for row in rows], [row.width for row in rows]))
    return {
        "x": float(ego.x), "y": float(ego.y), "yaw": float(ego.yaw), "speed": _ego_speed(ego),
        "speed_limit": _number(road, "speed_limit"),
        "acceleration": _ego_acceleration(ego),
        "road_polygon_local": lane_polygon,
        "obstacles_local": obstacle_geometry,
        # 全局真实OBB只用于奖励的同id匹配与中间时刻插值，不进入网络。
        "reward_obstacles_global": np.asarray([
            [row.obs_id, row.obs_type, row.center_x, row.center_y, row.heading, row.length, row.width]
            for row in rows], dtype=np.float64).reshape(-1, 7),
        "obstacles_valid": bool(obstacles is not None if obstacles_valid is None else obstacles_valid),
        "timestamp_ns": int(pd.Timestamp(ego.timestamp).value) if hasattr(ego, "timestamp") else 0,
        "lane_deviation": _number(road, "lane_deviation"),
        "inside_road": bool(len(lane_polygon) and point_in_polygon([0.0, 0.0], lane_polygon)),
        "minimum_obstacle_distance": minimum_distance,
        "collision_distance": collision_distance,
    }


class VehicleOfflineDataset:
    # 这个类像一个“装有很多训练卡片的盒子”。
    # len(dataset) 告诉你盒子里有多少张卡片。
    # dataset[index] 取出第 index 张卡片，返回该样本在每个字段中的值。
    # arrays 保存 NPZ 中的大数组；metadata 保存旁边 JSON 中的归一化参数和配置。
    #
    # 当前 v8 数据有两个训练目标：
    # 1. trajectory_actions：自车规划，shape=[80,3]，这是 RL action，内容是 s/l/v。
    # 2. dynamic_obstacle_actions：动态障碍物预测标签，shape=[8,30,2]，这是辅助监督任务。
    """Aligned offline transitions for multi-task planning and obstacle prediction."""
    def __init__(self, arrays, metadata):
        self.arrays = arrays
        self.metadata = metadata
        layout = metadata.get("observation_layout", {})
        expected_layout = observation_layout_metadata()
        # 既检查维度，也检查坐标语义、特征顺序和静态速度删除等格式变更。
        if layout.get("revision") != expected_layout["revision"]:
            raise ValueError(
                "Dataset pose layout revision mismatch: expected %s, got %r. "
                "Rebuild the NPZ with vehicle-build-dataset for local ego pose."
                % (expected_layout["revision"], layout.get("revision")))
        if layout.get("version") != expected_layout["version"]:
            raise ValueError(
                "Dataset observation layout version mismatch: expected v%d, got %r. "
                "Rebuild the NPZ with the current vehicle-build-dataset."
                % (expected_layout["version"], layout.get("version")))
        if int(arrays["observations"].shape[1]) != expected_layout["observation_dim"]:
            raise ValueError(
                "Dataset observation_dim mismatch: expected %d, got %d. "
                "Rebuild the NPZ with the current vehicle-build-dataset (ego Frenet s/l layout)."
                % (expected_layout["observation_dim"], arrays["observations"].shape[1]))

    def __len__(self):
        return len(self.arrays["observations"])

    def __getitem__(self, index):
        return {key: value[index] for key, value in self.arrays.items() if len(value) == len(self)}

    @property
    def observation_dim(self):
        return int(self.arrays["observations"].shape[1])

    @property
    def action_shape(self):
        return tuple(self.arrays["trajectory_actions"].shape[1:])

    def task_indices(self, split, task):
        from .scenes import task_indices
        return task_indices(self.arrays, split, task)

    def indices(self, split):
        return np.where(self.arrays["splits"] == split)[0]

    def normalized_observations(self):
        return self.normalize_observation_values(self.arrays["observations"])

    def normalize_observation_values(self, values):
        """Normalize continuous values while keeping every 0/1 validity mask unchanged."""
        values = np.asarray(values, dtype=np.float32)
        mean = np.asarray(self.metadata["observation_mean"], dtype=np.float32)
        std = np.asarray(self.metadata["observation_std"], dtype=np.float32)
        normalized = (values - mean) / std
        mask_indices = self.metadata.get(
            "observation_layout", {}).get(
                "preserve_unnormalized_indices", PRESERVE_UNNORMALIZED_INDICES)
        normalized[..., mask_indices] = values[..., mask_indices]
        return normalized.astype(np.float32)

    def normalized_actions(self):
        # 现在 RL action 只代表自车规划路径，不再把障碍物预测拼进 action。
        center = np.asarray(self.metadata["action_center"], dtype=np.float32)
        scale = np.asarray(self.metadata["action_scale"], dtype=np.float32)
        # 正确标签归一化后可能超过 ±1，不能把它剪掉。
        # 例如真实 l=-2.2m 归一化成 -1.4 时必须保留 -1.4。
        # NPZ 已保存未裁剪标签，所以已有数据集也能直接使用。
        ego = (self.arrays["trajectory_actions"] - center) / scale
        return ego

    def normalized_dynamic_obstacle_actions(self):
        # 障碍物预测是辅助监督任务，单独归一化，单独给 obstacle_head 训练。
        if "dynamic_obstacle_actions" not in self.arrays:
            return np.zeros((len(self), 0), dtype=np.float32)
        obstacle_center = np.asarray(self.metadata["dynamic_obstacle_action_center"], dtype=np.float32)
        obstacle_scale = np.asarray(self.metadata["dynamic_obstacle_action_scale"], dtype=np.float32)
        # 与规划标签一致：只缩放，不裁剪；真实未来位置可以超过归一化的 ±1。
        # NPZ 中保留的是原始物理标签，已有数据集不必仅为这项修改重新生成。
        # 无效目标/时间点仍由下面的 mask 置零，不参与有效监督。
        obstacle = (self.arrays["dynamic_obstacle_actions"] - obstacle_center) / obstacle_scale
        obstacle = obstacle * self.arrays.get("dynamic_obstacle_action_masks", 1.0)[..., None]
        return obstacle.astype(np.float32)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(str(path), **self.arrays)
        with open(str(path) + ".json", "w", encoding="utf-8") as handle:
            json.dump(self.metadata, handle, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        loaded = np.load(str(path), allow_pickle=False)
        arrays = {key: loaded[key] for key in loaded.files}
        with open(str(path) + ".json", encoding="utf-8") as handle:
            metadata = json.load(handle)
        return cls(arrays, metadata)

    @classmethod
    def from_csv(cls, data_dir, config=None, reward_config=None, recording_id=None):
        config = config or DatasetConfig()
        if (not np.isfinite(config.opposite_heading_threshold_deg)
                or not 0 < config.opposite_heading_threshold_deg <= 180):
            raise ValueError("opposite_heading_threshold_deg must be in (0,180]")
        coverage_tolerances = [config.ego_s_backward_tolerance_m,
                               config.centerline_forward_shortfall_tolerance_m]
        if not np.isfinite(coverage_tolerances).all() or min(coverage_tolerances) < 0:
            raise ValueError("Centerline coverage tolerances must be finite non-negative meters")
        reward_config = reward_config or RewardConfig()
        recording_id = _resolve_recording_id(data_dir, recording_id)
        if config.max_obstacles != STATIC_OBSTACLE_COUNT:
            raise ValueError(
                "The road-encoder observation layout requires max_obstacles=%d, got %d"
                % (STATIC_OBSTACLE_COUNT, config.max_obstacles))
        ego = _load_csv(data_dir, "egocar", recording_id)
        road = _load_csv(data_dir, "mapinfo", recording_id)
        obstacle = _load_csv(data_dir, "obstacle", recording_id)
        task = _load_csv(data_dir, "taskinfo", recording_id)
        intervals = _episode_intervals(task, ego.timestamp.iloc[-1])
        if not intervals:
            raise ValueError("No task start/finish intervals could be inferred")

        road_times = road.timestamp.values.astype("datetime64[ns]").astype(np.int64)
        obstacle_groups = _prepare_obstacle_groups(obstacle)
        obstacle_lookup = link_observations(obstacle_groups)
        obstacle_group_times = np.array(sorted(obstacle_groups), dtype="datetime64[ns]").astype(np.int64)
        tolerance_ns = int(config.alignment_tolerance_seconds * 1e9)
        decision_ns = int(1e9 / config.decision_hz)
        episode_records = []
        episode_plans = []
        total_sample_points = 0

        # 先把每个 episode 要抽取的 10Hz 时间点算出来。
        # 这样后面真正处理道路/障碍物时，可以显示完整进度条，避免看起来像“卡死”。
        for episode_id, (start, end, completed) in enumerate(intervals):
            segment = ego[(ego.timestamp >= start) & (ego.timestamp <= end)].copy()
            if len(segment) < 2:
                continue
            ego_ns = segment.timestamp.values.astype("datetime64[ns]").astype(np.int64)
            grid = np.arange(ego_ns[0], ego_ns[-1] + 1, decision_ns, dtype=np.int64)
            indices = np.searchsorted(ego_ns, grid, side="left")
            indices = np.clip(indices, 0, len(segment) - 1)
            indices = np.unique(indices)
            episode_plans.append((episode_id, segment, indices, completed))
            total_sample_points += len(indices)

        observation_progress = _ProgressBar(
            total_sample_points, "build %s observations" % recording_id)
        next_output_episode_id = 0
        original_episode_count = 0
        split_episode_count = 0
        dropped_split_gap_records = 0
        reverse_cleaned_episodes = 0
        reverse_removed_records = 0
        heading_counts = dict(abnormal_frames=0, invalid_frames=0, current_opposite=0,
                              future_opposite=0, invalid_heading=0, invalid_time_window=0)
        for episode_id, segment, indices, completed in episode_plans:
            original_end = segment.timestamp.iloc[-1]
            cleaned_end, removed_records, cleaned = _clean_episode_end_for_reverse(
                segment, original_end, completed, config)
            if cleaned:
                reverse_cleaned_episodes += 1
                reverse_removed_records += removed_records
                segment = segment[segment.timestamp < cleaned_end].copy()
                indices = indices[indices < len(segment)]
                completed = False
                if len(segment) < 2 or len(indices) < 2:
                    continue
            records = []
            heading_times, heading_statuses = [], []
            for local_index in indices:
                ego_row = segment.iloc[int(local_index)]
                timestamp_ns = int(ego_row.timestamp.value)
                # 即使本帧地图缺失而不构建observation，也必须留在清洗时间轴上。
                heading_times.append(timestamp_ns)
                heading_statuses.append(2)
                road_index = _previous_index(road_times, timestamp_ns, tolerance_ns)
                obstacle_index = _previous_index(obstacle_group_times, timestamp_ns, tolerance_ns)
                if road_index is None:
                    observation_progress.update()
                    continue
                road_row = road.iloc[road_index]
                if _number(road_row, "map_match_valid", 1.0) < 0.5:
                    observation_progress.update()
                    continue
                obstacle_frame = None
                if obstacle_index is not None:
                    key = pd.Timestamp(obstacle_group_times[obstacle_index])
                    obstacle_frame = obstacle_groups.get(key)
                selected_dynamic_ids = _dynamic_obstacle_ids(
                    obstacle_frame, config.max_dynamic_obstacles)
                task_vector = np.empty(0, dtype=np.float32)  # v9任务表只参与划分与清洗
                observation, minimum_distance, local_lines = _observation(
                    ego_row, road_row, obstacle_frame, task_vector, config.max_obstacles,
                    selected_dynamic_ids, obstacle_lookup, obstacle_group_times, timestamp_ns,
                    tolerance_ns, decision_ns)
                if config.clean_opposite_heading:
                    heading_statuses[-1] = _opposite_heading_status(
                        local_lines.get("centerline_points", []), config.opposite_heading_threshold_deg)
                records.append({
                    "ego": ego_row, "road": road_row, "observation": observation,
                    "dynamic_obstacle_ids": np.asarray(selected_dynamic_ids, dtype=np.int32),
                    "local_lines": local_lines,
                    "aux": _row_aux(
                        ego_row, road_row, local_lines, minimum_distance, config.collision_distance,
                        obstacles=obstacle_frame,
                        # 整份障碍物CSV为空沿用无障碍物采集约定；非空文件的对齐失败则为未知。
                        obstacles_valid=obstacle_frame is not None or obstacle.empty),
                    "timestamp": timestamp_ns,
                })
                observation_progress.update()
            if len(records) >= 2:
                if config.clean_opposite_heading:
                    heading_counts["abnormal_frames"] += int(np.count_nonzero(np.asarray(heading_statuses) == 1))
                    heading_counts["invalid_frames"] += int(np.count_nonzero(np.asarray(heading_statuses) == 2))
                    reasons = dict(zip(heading_times, _heading_window_reasons(
                        heading_times, heading_statuses, int(config.horizon_seconds * 1e9))))
                    for record in records:
                        record["heading_rejection"] = reasons[record["timestamp"]]
                original_episode_count += 1
                split_pieces = _split_episode_records(records, completed, config)
                split_episode_count += len(split_pieces)
                dropped_split_gap_records += max(0, len(records) - sum(len(piece) for piece, _ in split_pieces))
                for piece_records, piece_completed in split_pieces:
                    episode_records.append((next_output_episode_id, piece_records, piece_completed))
                    next_output_episode_id += 1
        observation_progress.close()
        print(
            "recording=%s original_episodes=%d split_episodes=%d dropped_split_gap_records=%d "
            "max_episode_seconds=%.1f split_gap_seconds=%.1f" %
            (recording_id, original_episode_count, split_episode_count, dropped_split_gap_records,
             float(config.max_episode_seconds), float(config.episode_split_gap_seconds)),
            flush=True)

        observations, next_observations = [], []
        reward_coverage, reward_flags, reward_time_ok, bc_valid = [], [], [], []
        match_stats = Counter()
        reward_quality_invalid_windows = 0
        reward_quality_max_substeps = 0
        reward_quality_devices = set()
        reward_quality_invalid_reasons = {}
        actions, xy_actions, dynamic_actions, dynamic_masks, rewards = [], [], [], [], []
        terminals, timeouts, episode_ids, timestamps, reward_terms = [], [], [], [], []
        episode_completion = {}
        dropped_invalid_centerline_records = 0
        dropped_large_lateral_offset_records = 0
        coverage_removed = {"invalid_geometry_or_distance": 0,
                            "ego_s_mismatch": 0, "forward_coverage_shortfall": 0}
        usable_transition_counts = [
            max(0, len(records) - int(config.num_waypoints))
            for _, records, _ in episode_records
        ]
        dropped_horizon_tail_records = int(sum(
            min(len(records), int(config.num_waypoints))
            for _, records, _ in episode_records
        ))
        transition_progress = _ProgressBar(
            sum(usable_transition_counts), "build %s transitions" % recording_id)
        for episode_id, records, completed in episode_records:
            episode_completion[episode_id] = completed
            from .trajectory_rewards import score_episode, REVISION as REWARD_REVISION
            score_table = score_episode(
                records, reward_config, VehicleFootprintConfig(), int(config.num_waypoints),
                config.decision_hz, device=config.reward_device, batch_size=config.reward_batch_size)
            if score_table is not None:
                match_stats.update(score_table["match_stats"])
                reward_quality_devices.add(score_table["device"])
                reward_quality_max_substeps = max(reward_quality_max_substeps, score_table["max_substeps"])
                for reason, count in score_table["invalid_reasons"].items():
                    reward_quality_invalid_reasons[reason] = reward_quality_invalid_reasons.get(reason, 0) + count
                print("recording=%s reward_episode=%s device=%s quality_windows=%d valid=%d invalid_reasons=%s" %
                      (recording_id, episode_id, score_table["device"], len(score_table["valid"]),
                       int(score_table["valid"].sum()), score_table["invalid_reasons"]), flush=True)
            # 只使用未来 8 秒完整存在的样本。
            # 旧逻辑会在段尾用最后一个点重复补齐未来轨迹；长 episode 切成很多段后，
            # 每段末尾都会产生一批假标签，这是训练变差的主要原因。
            for i in range(max(0, len(records) - int(config.num_waypoints))):
                current = records[i]
                if not score_table["valid"][i]:
                    reward_quality_invalid_windows += 1  # 只记录，保留独立的监督任务
                if config.clean_opposite_heading:
                    reason = current.get("heading_rejection")
                    if reason is None:
                        times = np.asarray([r["timestamp"] for r in records[i:i + config.num_waypoints + 1]])
                        expected_ns = int(1e9 / config.decision_hz)
                        # 不允许缺帧后用更晚的第80条记录把8秒标签拉长。
                        if (np.any(np.diff(times) <= 0) or np.any(np.diff(times) > 1.5 * expected_ns)
                                or abs(times[-1] - times[0] - config.horizon_seconds * 1e9) > 0.5 * expected_ns):
                            reason = "invalid_time_window"
                    if reason is not None:
                        heading_counts[reason] += 1
                        transition_progress.update()
                        continue
                centerline = np.asarray(
                    current["local_lines"].get("centerline_points", []),
                    dtype=np.float32)
                if centerline.ndim != 2 or centerline.shape[1] != 2 or len(centerline) < 2:
                    dropped_invalid_centerline_records += 1
                    transition_progress.update()
                    continue
                reason = _centerline_coverage_rejection(centerline, current["road"], config)
                if reason is not None:
                    coverage_removed[reason] += 1
                    transition_progress.update()
                    continue
                future_xy = []
                for offset in range(1, config.num_waypoints + 1):
                    target = records[i + offset]["ego"]
                    relative = global_to_ego([[target.x, target.y]], current["ego"].x, current["ego"].y, current["ego"].yaw)[0]
                    future_xy.append([relative[0], relative[1], _ego_speed(target)])
                trajectory_xy = np.asarray(future_xy, dtype=np.float32)
                try:
                    frenet = xy_to_frenet(trajectory_xy[:, :2], centerline)
                except ValueError:
                    dropped_invalid_centerline_records += 1
                    transition_progress.update()
                    continue
                # s/l 坐标必须依赖“当前中心线”这把尺子。
                # 如果未来轨迹投影后 |l| 已经超过 3 米，说明车未来不再贴着这条中心线走，
                # 可能是路口、换参考线、泊车/掉头或 map_info 选线不合适。
                # 这种样本会让模型学到“离中心线十几米也正常”，所以直接丢掉。
                if np.nanmax(np.abs(frenet[:, 1])) > float(config.max_abs_lateral_offset_m):
                    dropped_large_lateral_offset_records += 1
                    transition_progress.update()
                    continue
                trajectory = np.column_stack([
                    frenet[:, 0], frenet[:, 1], trajectory_xy[:, 2],
                ]).astype(np.float32)
                obstacle_future, obstacle_future_mask = _dynamic_future_actions(
                    current["dynamic_obstacle_ids"], current["ego"], current["timestamp"],
                    obstacle_lookup, obstacle_group_times, tolerance_ns, decision_ns)
                is_last = i + int(config.num_waypoints) >= len(records) - 1
                # reward, terms, _, _ = compute_reward(
                #     current["aux"], records[i + 1]["aux"], trajectory_xy,
                #     completed=completed and is_last, config=reward_config,
                # )  # 原单帧调用保留，改为单帧+8秒质量的GPU批量结果。
                terms = dict(zip(score_table["names"], score_table["terms"][i].tolist()))
                # 完成事件只保留在原来最后一个可用转移，不因8秒窗口包含终点而逐帧重复奖励。
                terms["completion"] = reward_config.completion * float(completed and is_last)
                reward = float(sum(terms.values()))
                reward_flags.append(score_table["interval_flags"][i])
                reward_time_ok.append(score_table["time_ok"][i])
                bc_valid.append(current["aux"]["obstacles_valid"])
                reward_coverage.append(float(score_table["coverage"][i]))
                observations.append(current["observation"])
                next_observations.append(records[i + 1]["observation"])
                actions.append(trajectory)
                xy_actions.append(trajectory_xy)
                dynamic_actions.append(obstacle_future)
                dynamic_masks.append(obstacle_future_mask)
                rewards.append(reward)
                terminals.append(completed and is_last)
                timeouts.append((not completed) and is_last)
                episode_ids.append(episode_id)
                timestamps.append(current["timestamp"])
                reward_terms.append([terms[key] for key in sorted(terms)])
                transition_progress.update()
        transition_progress.close()
        print("recording=%s opposite_heading_cleaning=%s" % (recording_id, heading_counts), flush=True)
        print("recording=%s centerline_coverage_removed=%s" %
              (recording_id, coverage_removed), flush=True)

        if not observations:
            raise ValueError(
                "No usable transitions after horizon and cleaning checks. "
                "Check the reported centerline coverage removals and source map geometry.")

        arrays = {
            "observations": np.asarray(observations, dtype=np.float32),
            "next_observations": np.asarray(next_observations, dtype=np.float32),
            "trajectory_actions": np.asarray(actions, dtype=np.float32),
            "trajectory_xy_actions": np.asarray(xy_actions, dtype=np.float32),
            "dynamic_obstacle_actions": np.asarray(dynamic_actions, dtype=np.float32),
            "dynamic_obstacle_action_masks": np.asarray(dynamic_masks, dtype=np.float32),
            "rewards": np.asarray(rewards, dtype=np.float32),
            "terminals": np.asarray(terminals, dtype=np.bool_),
            "timeouts": np.asarray(timeouts, dtype=np.bool_),
            "episode_ids": np.asarray(episode_ids, dtype=np.int32),
            "timestamps": np.asarray(timestamps, dtype=np.int64),
            "reward_terms": np.asarray(reward_terms, dtype=np.float32),
            "trajectory_reward_coverage": np.asarray(reward_coverage, dtype=np.float32),
            "bc_valid": np.asarray(bc_valid, dtype=bool),
            "reward_interval_flags": np.asarray(reward_flags, dtype=np.uint8),
            "reward_horizon_valid": np.asarray(reward_time_ok, dtype=bool),
        }
        arrays["reward_interval_mask"] = arrays["reward_interval_flags"] == 0
        arrays["reward_valid"] = arrays["reward_interval_mask"].all(1) & arrays["reward_horizon_valid"]
        arrays["prediction_valid"] = arrays["dynamic_obstacle_action_masks"].any(axis=(1,2))
        # 无效奖励不拿0分冒充安全，训练入口必须按 reward_valid 选取。
        arrays["rewards"][~arrays["reward_valid"]] = np.nan
        arrays["reward_terms"][~arrays["reward_valid"]] = np.nan
        unique_episodes = sorted(set(episode_ids))
        train_count = max(1, int(len(unique_episodes) * config.split_train))
        validation_count = max(1, int(len(unique_episodes) * config.split_validation)) if len(unique_episodes) >= 3 else 0
        train_episodes = set(unique_episodes[:train_count])
        validation_episodes = set(unique_episodes[train_count:train_count + validation_count])
        splits = np.array([
            "train" if ep in train_episodes else "validation" if ep in validation_episodes else "test"
            for ep in episode_ids
        ])
        arrays["splits"] = splits
        train_mask = (splits == "train") & arrays["bc_valid"]
        if not train_mask.any():
            raise ValueError("No usable BC samples in training split")
        observation_mean, observation_std = observation_normalization_statistics(
            arrays["observations"][train_mask])
        train_actions = arrays["trajectory_actions"][train_mask]
        low = np.percentile(train_actions, 0.5, axis=0)
        high = np.percentile(train_actions, 99.5, axis=0)
        action_center = (low + high) * 0.5
        action_scale = np.maximum((high - low) * 0.5, 1e-3)
        train_obstacle_actions = arrays["dynamic_obstacle_actions"][train_mask]
        train_obstacle_masks = arrays["dynamic_obstacle_action_masks"][train_mask][..., None] > 0.5
        valid_obstacle_values = train_obstacle_actions[train_obstacle_masks.repeat(2, axis=-1)].reshape(-1, 2)
        if len(valid_obstacle_values):
            obstacle_low = np.percentile(valid_obstacle_values, 0.5, axis=0)
            obstacle_high = np.percentile(valid_obstacle_values, 99.5, axis=0)
            obstacle_center = (obstacle_low + obstacle_high) * 0.5
            obstacle_scale = np.maximum((obstacle_high - obstacle_low) * 0.5, 1e-3)
        else:
            obstacle_center = np.zeros(2, dtype=np.float32)
            obstacle_scale = np.ones(2, dtype=np.float32)
        metadata = {
            "observation_normalization_revision": NORMALIZATION_REVISION,
            "recording_id": recording_id,
            "config": config.to_dict(), "reward_config": asdict(reward_config),
            # "reward_revision": "speed_accel_circle_obb_corners_20261027",  # 旧版保留。
            "reward_revision": REWARD_REVISION,
            "trajectory_reward": {
                "scheme": "A", "horizon_seconds": float(config.horizon_seconds),
                "next_state_steps": 1, "base_reward_preserved": True,
                "weight": float(reward_config.trajectory_quality_weight),
                "obstacle_time_aggregation": "mean_buffer_max_penetration",
                "obstacle_object_aggregation": "worst_object",
                "invalid_windows_removed": 0,
                "invalid_reward_candidates": int(reward_quality_invalid_windows),
                "matching": dict(match_stats),
                "interval_flag_bits": ["context","time","substep_limit","ambiguous_id","type_change","motion_jump","unresolved_near"],
                "matching_policy": {"max_gap_frames": 3, "max_speed_mps": 30., "gap_speed_mps": 12.},
                "invalid_window_reasons_nonexclusive": reward_quality_invalid_reasons,
                "devices": sorted(reward_quality_devices), "max_substeps_used": reward_quality_max_substeps,
                "empty_obstacle_csv_assumed_no_objects": bool(obstacle.empty),
                "missing_context_policy": "mask_rl_preserve_supervision",
            },
            "reward_footprint_config": asdict(VehicleFootprintConfig()),
            "observation_layout": observation_layout_metadata(),
            "observation_mean": observation_mean.tolist(), "observation_std": observation_std.tolist(),
            "action_center": action_center.tolist(), "action_scale": action_scale.tolist(),
            "dynamic_obstacle_action_center": obstacle_center.tolist(),
            "dynamic_obstacle_action_scale": obstacle_scale.tolist(),
            "reward_term_names": sorted(terms), "episodes": len(unique_episodes),
            "original_episodes": int(original_episode_count),
            "split_episodes": int(split_episode_count),
            "dropped_split_gap_records": int(dropped_split_gap_records),
            "dropped_horizon_tail_records": int(dropped_horizon_tail_records),
            "dropped_invalid_centerline_records": int(dropped_invalid_centerline_records),
            "dropped_large_lateral_offset_records": int(dropped_large_lateral_offset_records),
            "action_coordinate": "centerline_frenet_slv",
            "trajectory_xy_actions_usage": "evaluation_only_not_rl_action",
            "cleaning": {
                "opposite_heading": {
                    "enabled": bool(config.clean_opposite_heading),
                    "threshold_deg": float(config.opposite_heading_threshold_deg),
                    "horizon_seconds": float(config.horizon_seconds),
                    **heading_counts,
                },
                "centerline_coverage": {
                    "enabled": bool(config.clean_centerline_coverage),
                    "ego_s_backward_tolerance_m": float(config.ego_s_backward_tolerance_m),
                    "forward_shortfall_tolerance_m": float(config.centerline_forward_shortfall_tolerance_m),
                    "removed_by_reason": coverage_removed,
                    "removed_total": int(sum(coverage_removed.values())),
                },
                "reverse_before_finish_enabled": bool(config.clean_reverse_before_finish),
                "reverse_window_seconds": float(config.clean_reverse_window_seconds),
                "reverse_speed_threshold": float(config.reverse_speed_threshold),
                "episodes_cleaned": int(reverse_cleaned_episodes),
                "records_removed": int(reverse_removed_records),
                "max_abs_lateral_offset_m": float(config.max_abs_lateral_offset_m),
                "large_lateral_offset_records_removed": int(dropped_large_lateral_offset_records),
            },
            "episode_split_strategy": (
                "split long aligned episodes before future-label generation; "
                "max_episode_seconds=%.1f, gap_seconds=%.1f"
                % (float(config.max_episode_seconds), float(config.episode_split_gap_seconds))),
            "episode_completion": {str(k): bool(v) for k, v in episode_completion.items()},
        }
        from .scenes import scene_report
        metadata["scene_report"] = scene_report(arrays)
        return cls(arrays, metadata)


def reference_splits(path, arrays):
    """按采集号和原始分段编号冻结划分，同时校验共有时间点，防止错段。"""
    with np.load(path, allow_pickle=False) as old:
        mapping, anchors = {}, {}
        for r,e,t,s in zip(old['recording_ids'],old['source_episode_ids'],old['timestamps'],old['splits']):
            key = (str(r),int(e))
            if s not in ('train','validation','test') or mapping.setdefault(key,str(s)) != s:
                raise ValueError('Conflicting reference split: %r' % (key,))
            anchors[(str(r),int(t))] = key
    values, confirmed, required = [], set(), set()
    for r,e,t in zip(arrays['recording_ids'],arrays['source_episode_ids'],arrays['timestamps']):
        key = (str(r),int(e))
        required.add(key)
        if key not in mapping:
            raise ValueError('No reference split for %r' % (key,))
        anchor = anchors.get((str(r),int(t)))
        if anchor is not None:
            if anchor != key:
                raise ValueError('Reference episode shifted')
            confirmed.add(key)
        values.append(mapping[key])
    if confirmed != required:
        raise ValueError('Reference episode has no matching timestamp')
    return np.asarray(values)


def merge_recording_datasets(datasets, recording_ids, split_reference=None):
    """Merge recordings, then split all complete episodes as one shared pool.

    以前的逻辑是“每一段 recording 自己先分 train/validation/test”。
    如果某段 recording 只有 1~2 个 episode，就会报错。

    现在的逻辑是：
    1. 先把所有 recording 的 episode 合到一起，并重新编号；
    2. 再按完整 episode 统一分 train/validation/test；
    3. 同一个 episode 仍然不会被拆开，避免训练集偷看到验证/测试集的连续片段。
    """
    datasets = list(datasets)
    recording_ids = [str(value) for value in recording_ids]
    if not datasets or len(datasets) != len(recording_ids):
        raise ValueError("datasets and recording_ids must be non-empty and have equal length")
    base = datasets[0]
    for dataset in datasets[1:]:
        if (dataset.metadata.get("reward_revision") != base.metadata.get("reward_revision")
                or dataset.metadata.get("reward_config") != base.metadata.get("reward_config")
                or dataset.metadata.get("reward_term_names") != base.metadata.get("reward_term_names")):
            raise ValueError("Recordings use different reward revisions/configurations/columns")
        if dataset.observation_dim != base.observation_dim or dataset.action_shape != base.action_shape:
            raise ValueError("Recordings have incompatible observation/action shapes")
        if dataset.metadata.get("observation_layout", {}).get("version") != base.metadata.get(
                "observation_layout", {}).get("version"):
            raise ValueError("Recordings use different observation layout versions")
        if dataset.metadata.get("config") != base.metadata.get("config"):
            raise ValueError("Recordings use different dataset configurations")

    # 场景是派生信息，合并后统一计算，避免继承过期的分层标签。
    excluded = {"episode_ids", "source_episode_ids", "recording_ids", "splits",
                "scene_motion", "scene_context", "scene_stratum"}
    common_keys = [
        key for key, values in base.arrays.items()
        if key not in excluded and len(values) == len(base)
    ]
    combined_parts = {key: [] for key in common_keys}
    episode_parts, source_episode_parts, recording_parts = [], [], []
    completion, recording_counts = {}, {}
    next_episode_id = 0
    for dataset, recording_id in zip(datasets, recording_ids):
        for key in common_keys:
            if key not in dataset.arrays or len(dataset.arrays[key]) != len(dataset):
                raise ValueError("Recording %s is missing sample array '%s'" % (recording_id, key))
            if dataset.arrays[key].shape[1:] != base.arrays[key].shape[1:]:
                raise ValueError("Recording %s has incompatible array '%s'" % (recording_id, key))
            combined_parts[key].append(dataset.arrays[key])
        source_ids = np.asarray(dataset.arrays["episode_ids"], dtype=np.int32)
        unique_ids = sorted(int(value) for value in np.unique(source_ids))
        episode_map = {source: next_episode_id + offset for offset, source in enumerate(unique_ids)}
        global_ids = np.asarray([episode_map[int(value)] for value in source_ids], dtype=np.int32)
        episode_parts.append(global_ids)
        source_episode_parts.append(source_ids)
        recording_parts.append(np.full(len(dataset), recording_id, dtype="<U32"))
        source_completion = dataset.metadata.get("episode_completion", {})
        for source, global_id in episode_map.items():
            completion[str(global_id)] = bool(source_completion.get(str(source), False))
        next_episode_id += len(unique_ids)
        recording_counts[recording_id] = {
            "transitions": int(len(dataset)),
            "episodes": int(len(unique_ids)),
        }

    arrays = {key: np.concatenate(parts, axis=0) for key, parts in combined_parts.items()}
    arrays["episode_ids"] = np.concatenate(episode_parts)
    arrays["source_episode_ids"] = np.concatenate(source_episode_parts)
    arrays["recording_ids"] = np.concatenate(recording_parts)

    global_episode_ids = sorted(int(value) for value in np.unique(arrays["episode_ids"]))
    if not global_episode_ids:
        raise ValueError("Merged dataset has no episodes")
    episode_sizes = {
        episode: int(np.sum(arrays["episode_ids"] == episode))
        for episode in global_episode_ids
    }
    ordered = sorted(global_episode_ids, key=lambda value: (-episode_sizes[value], value))
    config_dict = base.metadata.get("config", {})
    target = {
        "train": len(arrays["episode_ids"]) * float(config_dict.get("split_train", 0.6)),
        "validation": len(arrays["episode_ids"]) * float(config_dict.get("split_validation", 0.2)),
        "test": len(arrays["episode_ids"]) * float(config_dict.get("split_test", 0.2)),
    }
    assignments = {}
    assigned_counts = {split: 0 for split in target}
    seed_order = ["train", "test", "validation"]
    for episode, split in zip(ordered, seed_order):
        assignments[episode] = split
        assigned_counts[split] += episode_sizes[episode]
    for episode in ordered[len(seed_order):]:
        split = max(target, key=lambda value: target[value] - assigned_counts[value])
        assignments[episode] = split
        assigned_counts[split] += episode_sizes[episode]
    arrays["splits"] = np.asarray([assignments[int(value)] for value in arrays["episode_ids"]])

    if split_reference is not None:
        arrays["splits"] = reference_splits(split_reference, arrays)
    for recording_id in recording_ids:
        recording_mask = arrays["recording_ids"] == recording_id
        recording_counts[recording_id]["splits"] = {
            split: int(np.sum(recording_mask & (arrays["splits"] == split)))
            for split in ("train", "validation", "test")
        }

    train_mask = arrays["splits"] == "train"
    if "bc_valid" in arrays:
        train_mask &= arrays["bc_valid"]
    if not train_mask.any():
        raise ValueError("Merged dataset has no training transitions")
    observation_mean, observation_std = observation_normalization_statistics(
        arrays["observations"][train_mask])
    train_actions = arrays["trajectory_actions"][train_mask]
    low = np.percentile(train_actions, 0.5, axis=0)
    high = np.percentile(train_actions, 99.5, axis=0)
    if "dynamic_obstacle_actions" in arrays and "dynamic_obstacle_action_masks" in arrays:
        train_obstacle_actions = arrays["dynamic_obstacle_actions"][train_mask]
        train_obstacle_masks = arrays["dynamic_obstacle_action_masks"][train_mask][..., None] > 0.5
        valid_obstacle_values = train_obstacle_actions[train_obstacle_masks.repeat(2, axis=-1)].reshape(-1, 2)
        if len(valid_obstacle_values):
            obstacle_low = np.percentile(valid_obstacle_values, 0.5, axis=0)
            obstacle_high = np.percentile(valid_obstacle_values, 99.5, axis=0)
            obstacle_center = (obstacle_low + obstacle_high) * 0.5
            obstacle_scale = np.maximum((obstacle_high - obstacle_low) * 0.5, 1e-3)
        else:
            obstacle_center = np.zeros(2, dtype=np.float32)
            obstacle_scale = np.ones(2, dtype=np.float32)
    else:
        obstacle_center = np.zeros(2, dtype=np.float32)
        obstacle_scale = np.ones(2, dtype=np.float32)

    metadata = copy.deepcopy(base.metadata)
    metadata["trajectory_reward_by_recording"] = {
        rid: copy.deepcopy(ds.metadata.get("trajectory_reward", {}))
        for rid, ds in zip(recording_ids, datasets)
    }
    if "trajectory_reward" in metadata:
        metadata["trajectory_reward"]["invalid_windows_removed"] = sum(
            ds.metadata.get("trajectory_reward", {}).get("invalid_windows_removed", 0) for ds in datasets)
        metadata["trajectory_reward"]["devices"] = sorted({
            device for ds in datasets for device in ds.metadata.get("trajectory_reward", {}).get("devices", [])})
        metadata["trajectory_reward"]["max_substeps_used"] = max(
            ds.metadata.get("trajectory_reward", {}).get("max_substeps_used", 0) for ds in datasets)
        metadata["trajectory_reward"]["invalid_reward_candidates"] = sum(
            ds.metadata["trajectory_reward"].get("invalid_reward_candidates",0) for ds in datasets)
        metadata["trajectory_reward"]["matching"] = dict(sum(
            (Counter(ds.metadata["trajectory_reward"].get("matching",{})) for ds in datasets),Counter()))
        reasons = {}
        for ds in datasets:
            for key, count in ds.metadata.get("trajectory_reward", {}).get("invalid_window_reasons_nonexclusive", {}).items():
                reasons[key] = reasons.get(key, 0) + count
        metadata["trajectory_reward"]["invalid_window_reasons_nonexclusive"] = reasons
    metadata["opposite_heading_cleaning_by_recording"] = {
        rid: copy.deepcopy(ds.metadata.get("cleaning", {}).get("opposite_heading", {}))
        for rid, ds in zip(recording_ids, datasets)
    }
    # 合并后保留每次采集的清洗统计，避免只看见第一个recording的数量。
    metadata["centerline_coverage_cleaning_by_recording"] = {
        rid: copy.deepcopy(ds.metadata.get("cleaning", {}).get("centerline_coverage", {}))
        for rid, ds in zip(recording_ids, datasets)
    }
    metadata.pop("recording_id", None)
    metadata["recording_ids"] = recording_ids
    metadata["recording_counts"] = recording_counts
    metadata["normalization_source"] = "combined train split only"
    metadata["split_strategy"] = (
        "global complete-episode split after merging all recordings; "
        "episodes are never split across train/validation/test")
    metadata["observation_mean"] = observation_mean.tolist()
    metadata["observation_normalization_revision"] = NORMALIZATION_REVISION
    metadata["observation_std"] = observation_std.tolist()
    metadata["action_center"] = ((low + high) * 0.5).tolist()
    metadata["action_scale"] = np.maximum((high - low) * 0.5, 1e-3).tolist()
    metadata["dynamic_obstacle_action_center"] = obstacle_center.tolist()
    metadata["dynamic_obstacle_action_scale"] = obstacle_scale.tolist()
    metadata["episodes"] = int(next_episode_id)
    metadata["episode_completion"] = completion
    if split_reference is not None:
        metadata["split_strategy"] = "frozen recording/source episode, timestamp checked"
        metadata["split_reference"] = str(split_reference)
    if "reward_valid" in arrays:
        from .scenes import scene_report
        metadata["scene_report"] = scene_report(arrays)
    return VehicleOfflineDataset(arrays, metadata)
