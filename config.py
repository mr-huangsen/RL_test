# 【最新修改：2026-11-04】方式A新增8秒轨迹质量权重、越界事件权重和GPU插值精度配置。
# 原单帧奖励保留；轨迹项均以trajectory_前缀单独保存，任务完成不在未来窗口重复发放。
# 【历史修改：2026-10-27】
# RewardConfig新增限速匹配奖励和正向加速度惩罚；障碍物改为圆/OBB净空平方惩罚。
# progress/overspeed/curvature/smoothness奖励权重注释停用；collision改为重叠深度倍率1000。
# danger_distance/max_curvature只保留给已有评估指标，不再决定reward；车身和净空读取VehicleFootprintConfig。
# 修改后必须重建NPZ，已有文件中的reward不会自动改变。
# 【这个文件是做什么的】
# 这是项目所有“默认数字设置”的集中存放处，不是可直接运行的脚本。
# DatasetConfig 管数据采样和划分，RewardConfig 管奖励权重，
# TrackerConfig 管轨迹跟踪控制器的频率、PID 和限幅。
#
# 【什么时候需要改】
# 只有在你明确知道传感器频率、决策频率、轨迹长度或车辆控制限制变化时才修改。
# 改 DatasetConfig 后，旧 NPZ 不会自动变化，必须重新构建并使用新的输出版本。
# 改 RewardConfig 后，奖励定义会变化，新旧实验不能直接混在一起比较。
#
# 【初学者提醒】
# 不要为了“让分数好看”随意调奖励；每次修改都应记在实验配置和 PLAN.md 中。

from dataclasses import asdict, dataclass
from typing import Dict
import math


@dataclass
class VehicleFootprintConfig:
    """V9车身几何（米）：半径只取几何尺寸，0.5米净空独立加入碰撞loss。"""
    width_m: float = 1.6
    front_to_reference_m: float = 1.85
    rear_to_reference_m: float = 0.55
    safety_margin_m: float = 0.5

    def __post_init__(self):
        dimensions = (self.width_m, self.front_to_reference_m, self.rear_to_reference_m)
        if not all(math.isfinite(v) and v > 0 for v in dimensions):
            raise ValueError("Vehicle dimensions must be finite positive meters")
        if not math.isfinite(self.safety_margin_m) or self.safety_margin_m < 0:
            raise ValueError("Vehicle safety margin must be finite non-negative meters")

    def to_dict(self):
        return asdict(self)


@dataclass
class DatasetConfig:
    # 奖励的重几何计算分批放到GPU；auto遵循CUDA_VISIBLE_DEVICES，cpu可用于核对。
    reward_device: str = "auto"
    reward_batch_size: int = 32
    # 自车与就近中心线方向相反时，排除当前样本和未来标签经过异常帧的样本。
    clean_opposite_heading: bool = True
    opposite_heading_threshold_deg: float = 160.0
    sensor_hz: float = 10.0
    decision_hz: float = 10.0
    horizon_seconds: float = 8.0
    num_waypoints: int = 80
    obstacle_history_seconds: float = 2.0
    obstacle_prediction_seconds: float = 3.0
    max_obstacles: int = 10
    max_dynamic_obstacles: int = 8
    alignment_tolerance_seconds: float = 0.15
    gap_seconds: float = 0.5
    # 太长的 episode 会让 train/validation/test 只有很少几个“大块”，验证 loss 容易抖。
    # 所以构建数据集时，会把超过 max_episode_seconds 的 episode 切成多个小段。
    # 例如 60 秒一段，10Hz 下就是约 600 个训练点。
    # episode_split_gap_seconds 是切段之间故意丢掉的安全间隔，避免相邻片段太像导致数据泄漏。
    max_episode_seconds: float = 60.0
    episode_split_gap_seconds: float = 10.0
    # 数据清洗：如果任务结束前 clean_reverse_window_seconds 秒内出现倒车，
    # 就删除这段尾部数据。这样可以把“行车任务末尾泊车/倒车”从行车模型数据里剔除。
    clean_reverse_before_finish: bool = True
    clean_reverse_window_seconds: float = 120.0
    reverse_speed_threshold: float = -0.1
    # 数据清洗：把未来自车轨迹投影到“当前中心线”s/l 后，
    # 如果任意未来点的 |l| 超过这个阈值，就丢掉这条样本。
    # 小学生版：车未来已经离当前车道中心线太远了，说明这条中心线不是好尺子，
    # 这种样本会把 s/l 训练搞乱，所以先不喂给模型。
    max_abs_lateral_offset_m: float = 3.0
    # 道路覆盖清洗（单位米）：检查本帧重采样中心线是否覆盖自车附近的请求范围。
    clean_centerline_coverage: bool = True
    # backward_distance=5、容差=2时，自车s必须在[3,7]，等于边界可以保留。
    ego_s_backward_tolerance_m: float = 2.0
    # forward_distance=20、backward_distance=5、容差=2时，总长至少23米。
    centerline_forward_shortfall_tolerance_m: float = 2.0
    collision_distance: float = 0.6
    split_train: float = 0.6
    split_validation: float = 0.2

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


@dataclass
class RewardConfig:
    trajectory_quality_weight: float = 1.0
    # 除越界时长比例外，8秒内曾发生越界也扣分，防止短时越界被平均稀释。
    trajectory_offroad_any_weight: float = 20.0
    # 每0.1秒区间至少细分4次，相对扫掠每段尽量<=0.1m；超过32段视为覆盖不足。
    trajectory_min_substeps: int = 4
    trajectory_max_substeps: int = 32
    trajectory_max_motion_m: float = 0.1
    # progress: float = 2.0  # 2026-10-27停用，保留原配置供历史查阅。
    # overspeed: float = 1.0  # 由限速匹配奖惩替代。
    speed_tolerance_mps: float = 0.1
    speed_match_reward: float = 0.1
    # 超出容差后按总偏差扣分：偏差0.2m/s扣0.2，不是只扣超出容差的部分。
    speed_error_penalty_per_mps: float = 1.0
    acceleration_threshold_mps2: float = 1.0
    # 只惩罚正向a>1；每超出1m/s²扣1分，负加速度不在本次规则内。
    acceleration_penalty: float = 1.0
    obstacle: float = 2.0
    offroad: float = 20.0
    # collision: float = 100.0  # 旧版：距离<0.6米固定扣100分，现已停用。
    collision: float = 1000.0  # 几何重叠深度平方的倍率，与静态safety loss一致。
    # curvature: float = 0.2  # 2026-10-27停用。
    # smoothness: float = 0.1  # 2026-10-27停用。
    completion: float = 50.0
    # lane_deviation 来自 mapinfo.csv，表示真实车相对当前车道中心线的偏离。
    # 0.5m 内认为正常，不惩罚；超过 0.5m 后按平方惩罚。
    lane_deviation: float = 1.0
    lane_deviation_free_m: float = 0.5
    danger_distance: float = 2.0  # 仅保留评估场景分类；reward改用车身配置的安全净空。
    max_curvature: float = 1.0  # 仅保留评估曲率指标；曲率reward已停用。

    @classmethod
    def from_dict(cls, values):
        """读取历史NPZ用于评估时忽略四个停用权重；不重算或修改旧reward。"""
        retired = {"progress", "overspeed", "curvature", "smoothness"}
        return cls(**{key: value for key, value in values.items() if key not in retired})


@dataclass
class TrackerConfig:
    control_hz: float = 50.0
    lookahead_base: float = 0.5
    lookahead_gain: float = 0.5
    speed_kp: float = 1.5
    speed_ki: float = 0.2
    speed_kd: float = 0.05
    integral_limit: float = 2.0
    max_steer_rad: float = 0.35
    max_accel: float = 1.5
    max_brake: float = 6.5
