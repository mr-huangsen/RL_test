# 【这个文件是做什么的】
# 这里统一规定一条 observation（训练状态）中每一段数字放在哪里。
# dataset.py 按这个顺序制作数据，models.py 按同一个顺序拆开数据。
# 如果两边顺序不一致，网络会把道路点当成障碍物，训练结果会完全错误。
#
# 【本版本做了什么升级】
# 1. v9布局4283维：删任务/天气/障碍物distance_to_ego，旧v8不能混用。
# 2. 自车规划输出从车身坐标 [x, y, v] 改成中心线曲线坐标 [s, l, v]。
# 3. 自车未来时长从 10 秒缩短为 8 秒：10Hz × 8s = 80 个点。
# 4. 动态障碍物预测从 5 秒缩短为 3 秒：10Hz × 3s = 30 个点。
# 5. 道路点、静态障碍物、动态障碍物历史都增加 frenet_s/frenet_l。
# 6. 自车位姿用当前中心线投影的 frenet_s/frenet_l 替代 lane_deviation。
# 7. ROAD_META_FEATURES 只保留 traffic_light_status。
# 8. 道路状态字段不再一锅塞进 meta，而是放进 ROAD_CONDITION_FEATURES，
#    models.py 会把它们加到 freespace/当前道路/左右邻道对应 token 上。
# 9. 障碍物类型不再作为连续数字 type_norm/is_unknown_type 混进障碍物特征，
#    而是放进独立 type slice，由 models.py 用 embedding 编码。

# 训练和输出时间设置。这里是“模型数据格式”的常量，DatasetConfig 也会使用同样默认值。
DECISION_HZ = 10
EGO_FUTURE_SECONDS = 8
EGO_WAYPOINTS = DECISION_HZ * EGO_FUTURE_SECONDS
DYNAMIC_OBSTACLE_HISTORY_SECONDS = 2
DYNAMIC_OBSTACLE_HISTORY_STEPS = DECISION_HZ * DYNAMIC_OBSTACLE_HISTORY_SECONDS
DYNAMIC_OBSTACLE_FUTURE_SECONDS = 3
DYNAMIC_OBSTACLE_FUTURE_STEPS = DECISION_HZ * DYNAMIC_OBSTACLE_FUTURE_SECONDS

# 自车分两类特征：运动特征和位姿特征。
# models.py分别编码运动和位姿，再拼接投影为ego token；车身尺寸不输入该token。
EGO_MOTION_FEATURES = (
    "speed", "acceleration", "steer",
)
EGO_POSE_FEATURES = (
    "x", "y", "yaw_cos", "yaw_sin", "frenet_s", "frenet_l",
)
# 位姿前4项采用当前自车局部坐标：自车原点(0,0)，相对航向0，因此为0,0,1,0。
# 原始全局位置/航向仍用于转换道路、障碍物和专家轨迹，不作为这4项网络输入。
# s 从输入中心线第一个点开始累计，不是从自车位置开始，也不固定等于5米。
# l 为自车到同一中心线的有符号横向距离，沿点序方向左正右负。
# 与规划标签使用同一条已经重采样的中心线；原始 lane_deviation 仅继续用于奖励。
EGO_FEATURES = EGO_MOTION_FEATURES + EGO_POSE_FEATURES

# taskinfo.csv 新数据包只有 is_task_run 和 is_task_finish。
# 旧版 lane_id_count 已不存在，不再塞一个永远为 0 的假特征进网络。
TASK_FEATURES = ()  # v9不输入任务特征；原始任务表仍用于划分与清洗。

# ROAD_META_FEATURES 只保留真正的全局道路环境状态。
# 其他道路相关字段放到 ROAD_CONDITION_FEATURES，由模型贴到对应 road token 上。
ROAD_META_FEATURES = (
    "traffic_light_status",
)

# 道路状态条件特征。
# 小学生版：
# - is_in_freespace 跟 freespace_polygon 绑定。
# - current_* 跟当前道路绑定。
# - left_* 跟左邻道绑定。
# - right_* 跟右邻道绑定。
FREESPACE_CONDITION_FEATURES = (
    "is_in_freespace",
)
CURRENT_ROAD_CONDITION_FEATURES = (
    "current_lane_record_valid",
    "backward_distance",
    "forward_distance",
    "speed_limit",
    "is_left_boundary_over",
    "is_right_boundary_over",
)
LEFT_ROAD_CONDITION_FEATURES = (
    "left_lane_record_valid",
    "left_lane_backward_distance",
    "left_lane_forward_distance",
)
RIGHT_ROAD_CONDITION_FEATURES = (
    "right_lane_record_valid",
    "right_lane_backward_distance",
    "right_lane_forward_distance",
)
ROAD_CONDITION_FEATURES = (
    FREESPACE_CONDITION_FEATURES
    + CURRENT_ROAD_CONDITION_FEATURES
    + LEFT_ROAD_CONDITION_FEATURES
    + RIGHT_ROAD_CONDITION_FEATURES
)

ROAD_POLYLINE_NAMES = (
    "freespace_polygon",
    "centerline_points",
    "left_boundary_points",
    "right_boundary_points",
    "left_lane_centerline_points",
    "left_lane_left_boundary_points",
    "left_lane_right_boundary_points",
    "right_lane_centerline_points",
    "right_lane_left_boundary_points",
    "right_lane_right_boundary_points",
)

ROAD_POINTS_PER_POLYLINE = 32
ROAD_POINT_FEATURE_COUNT = 7
ROAD_POINT_FEATURES = (
    "relative_x", "relative_y", "delta_x", "delta_y",
    "frenet_s", "frenet_l", "valid_mask",
)

# 静态障碍物：obs_type == 5 的未知类型障碍物按静态障碍物处理。
STATIC_OBSTACLE_COUNT = 10
# 障碍物连续特征里不再包含 type_norm/is_unknown_type。
# 类型信息单独放到 STATIC_OBSTACLE_TYPE_SLICE / DYNAMIC_OBSTACLE_TYPE_SLICE。
STATIC_OBSTACLE_FEATURES = (
    "relative_x", "relative_y",
    "heading_cos", "heading_sin", "length", "width",
    "frenet_s", "frenet_l", "valid_mask",
)
STATIC_OBSTACLE_FEATURE_COUNT = len(STATIC_OBSTACLE_FEATURES)

# 动态障碍物：obs_type != 5，按同一个 obs_id 保留过去 2 秒历史。
DYNAMIC_OBSTACLE_COUNT = 8
# 动态历史仍保留速度，不能再直接别名到静态特征。
DYNAMIC_OBSTACLE_FEATURES = (
    "relative_x", "relative_y", "relative_vx", "relative_vy",
    "heading_cos", "heading_sin", "length", "width",
    "frenet_s", "frenet_l", "valid_mask",
)
DYNAMIC_OBSTACLE_FEATURE_COUNT = len(DYNAMIC_OBSTACLE_FEATURES)

# 为了少改旧评估代码，保留 OBSTACLE_* 这两个名字，默认指静态障碍物。
OBSTACLE_COUNT = STATIC_OBSTACLE_COUNT
OBSTACLE_FEATURE_COUNT = STATIC_OBSTACLE_FEATURE_COUNT

EGO_DIM = len(EGO_FEATURES)
TASK_DIM = len(TASK_FEATURES)
ROAD_META_DIM = len(ROAD_META_FEATURES)
ROAD_CONDITION_DIM = len(ROAD_CONDITION_FEATURES)
ROAD_POLYLINE_COUNT = len(ROAD_POLYLINE_NAMES)
ROAD_POLYLINE_DIM = ROAD_POLYLINE_COUNT * ROAD_POINTS_PER_POLYLINE * ROAD_POINT_FEATURE_COUNT
STATIC_OBSTACLE_DIM = STATIC_OBSTACLE_COUNT * STATIC_OBSTACLE_FEATURE_COUNT
STATIC_OBSTACLE_TYPE_DIM = STATIC_OBSTACLE_COUNT
DYNAMIC_OBSTACLE_HISTORY_DIM = (
    DYNAMIC_OBSTACLE_COUNT * DYNAMIC_OBSTACLE_HISTORY_STEPS * DYNAMIC_OBSTACLE_FEATURE_COUNT
)
DYNAMIC_OBSTACLE_TYPE_DIM = DYNAMIC_OBSTACLE_COUNT * DYNAMIC_OBSTACLE_HISTORY_STEPS
OBSTACLE_TYPE_EMBEDDING_COUNT = 16
OBSTACLE_DIM = STATIC_OBSTACLE_DIM

EGO_SLICE = slice(0, EGO_DIM)
TASK_SLICE = slice(EGO_SLICE.stop, EGO_SLICE.stop + TASK_DIM)
ROAD_META_SLICE = slice(TASK_SLICE.stop, TASK_SLICE.stop + ROAD_META_DIM)
ROAD_CONDITION_SLICE = slice(ROAD_META_SLICE.stop, ROAD_META_SLICE.stop + ROAD_CONDITION_DIM)
SCALAR_SLICE = slice(0, ROAD_META_SLICE.stop)
ROAD_POLYLINE_SLICE = slice(ROAD_CONDITION_SLICE.stop, ROAD_CONDITION_SLICE.stop + ROAD_POLYLINE_DIM)
STATIC_OBSTACLE_SLICE = slice(ROAD_POLYLINE_SLICE.stop, ROAD_POLYLINE_SLICE.stop + STATIC_OBSTACLE_DIM)
STATIC_OBSTACLE_TYPE_SLICE = slice(
    STATIC_OBSTACLE_SLICE.stop,
    STATIC_OBSTACLE_SLICE.stop + STATIC_OBSTACLE_TYPE_DIM,
)
OBSTACLE_SLICE = STATIC_OBSTACLE_SLICE
DYNAMIC_OBSTACLE_HISTORY_SLICE = slice(
    STATIC_OBSTACLE_TYPE_SLICE.stop,
    STATIC_OBSTACLE_TYPE_SLICE.stop + DYNAMIC_OBSTACLE_HISTORY_DIM,
)
DYNAMIC_OBSTACLE_TYPE_SLICE = slice(
    DYNAMIC_OBSTACLE_HISTORY_SLICE.stop,
    DYNAMIC_OBSTACLE_HISTORY_SLICE.stop + DYNAMIC_OBSTACLE_TYPE_DIM,
)
OBSERVATION_DIM = DYNAMIC_OBSTACLE_TYPE_SLICE.stop

EGO_ACTION_SHAPE = (EGO_WAYPOINTS, 3)
EGO_ACTION_DIM = EGO_WAYPOINTS * 3
EGO_ACTION_FEATURES = ("frenet_s", "frenet_l", "target_speed")
DYNAMIC_OBSTACLE_ACTION_SHAPE = (
    DYNAMIC_OBSTACLE_COUNT, DYNAMIC_OBSTACLE_FUTURE_STEPS, 2,
)
DYNAMIC_OBSTACLE_ACTION_FEATURES = ("relative_x", "relative_y")
DYNAMIC_OBSTACLE_ACTION_DIM = DYNAMIC_OBSTACLE_COUNT * DYNAMIC_OBSTACLE_FUTURE_STEPS * 2
POLICY_ACTION_DIM = EGO_ACTION_DIM

FREESPACE_CONDITION_SLICE = slice(
    ROAD_CONDITION_SLICE.start,
    ROAD_CONDITION_SLICE.start + len(FREESPACE_CONDITION_FEATURES),
)
CURRENT_ROAD_CONDITION_SLICE = slice(
    FREESPACE_CONDITION_SLICE.stop,
    FREESPACE_CONDITION_SLICE.stop + len(CURRENT_ROAD_CONDITION_FEATURES),
)
LEFT_ROAD_CONDITION_SLICE = slice(
    CURRENT_ROAD_CONDITION_SLICE.stop,
    CURRENT_ROAD_CONDITION_SLICE.stop + len(LEFT_ROAD_CONDITION_FEATURES),
)
RIGHT_ROAD_CONDITION_SLICE = slice(
    LEFT_ROAD_CONDITION_SLICE.stop,
    LEFT_ROAD_CONDITION_SLICE.stop + len(RIGHT_ROAD_CONDITION_FEATURES),
)
SPEED_LIMIT_INDEX = CURRENT_ROAD_CONDITION_SLICE.start + CURRENT_ROAD_CONDITION_FEATURES.index("speed_limit")

# 归一化坐标和连续数值时，0/1 掩码必须保持原样，否则模型无法判断哪些补零点无效。
ROAD_MASK_INDICES = tuple(
    ROAD_POLYLINE_SLICE.start + i * ROAD_POINT_FEATURE_COUNT + (ROAD_POINT_FEATURE_COUNT - 1)
    for i in range(ROAD_POLYLINE_COUNT * ROAD_POINTS_PER_POLYLINE)
)
STATIC_OBSTACLE_MASK_INDICES = tuple(
    STATIC_OBSTACLE_SLICE.start + i * STATIC_OBSTACLE_FEATURE_COUNT + (STATIC_OBSTACLE_FEATURE_COUNT - 1)
    for i in range(STATIC_OBSTACLE_COUNT)
)
DYNAMIC_OBSTACLE_HISTORY_MASK_INDICES = tuple(
    DYNAMIC_OBSTACLE_HISTORY_SLICE.start + i * DYNAMIC_OBSTACLE_FEATURE_COUNT + (DYNAMIC_OBSTACLE_FEATURE_COUNT - 1)
    for i in range(DYNAMIC_OBSTACLE_COUNT * DYNAMIC_OBSTACLE_HISTORY_STEPS)
)
OBSTACLE_MASK_INDICES = STATIC_OBSTACLE_MASK_INDICES
STATIC_OBSTACLE_TYPE_INDICES = tuple(
    range(STATIC_OBSTACLE_TYPE_SLICE.start, STATIC_OBSTACLE_TYPE_SLICE.stop)
)
DYNAMIC_OBSTACLE_TYPE_INDICES = tuple(
    range(DYNAMIC_OBSTACLE_TYPE_SLICE.start, DYNAMIC_OBSTACLE_TYPE_SLICE.stop)
)
PRESERVE_UNNORMALIZED_INDICES = (
    ROAD_MASK_INDICES
    + STATIC_OBSTACLE_MASK_INDICES
    + DYNAMIC_OBSTACLE_HISTORY_MASK_INDICES
    + STATIC_OBSTACLE_TYPE_INDICES
    + DYNAMIC_OBSTACLE_TYPE_INDICES
)


def v9_training_metadata(footprint_config):
    """Checkpoint必须记录GRU结构、时间编码和本次训练使用的车身配置。"""
    return {
        "obstacle_decoder": {"type": "gru", "hidden_size": 128, "input_size": 16,
                             "num_layers": 1, "time_encoding": "integer_sincos_1_to_8_normalized_horizon",
                             "future_steps": DYNAMIC_OBSTACLE_FUTURE_STEPS,
                             "future_seconds": DYNAMIC_OBSTACLE_FUTURE_SECONDS},
        "vehicle_footprint": footprint_config.to_dict(),
    }


def validate_v9_training_metadata(training):
    from .config import VehicleFootprintConfig
    expected = v9_training_metadata(VehicleFootprintConfig())["obstacle_decoder"]
    if training.get("obstacle_decoder") != expected:
        raise ValueError("V9 requires matching GRU decoder/time encoding metadata; retrain with v9")
    if "vehicle_footprint" not in training:
        raise ValueError("V9 checkpoint is missing vehicle_footprint configuration")
    VehicleFootprintConfig(**training["vehicle_footprint"])


def validate_checkpoint_pose_layout(metadata):
    """相同维度不代表相同语义：禁止把旧全局位姿模型当作局部位姿模型使用。"""
    expected = observation_layout_metadata()["revision"]
    actual = metadata.get("observation_layout", {}).get("revision")
    if actual != expected:
        raise ValueError(
            "Checkpoint pose layout mismatch: expected %s, got %r. "
            "Use a model trained with the rebuilt local-ego-pose dataset."
            % (expected, actual))


def observation_layout_metadata():
    """Return JSON-safe layout information stored beside every generated NPZ."""
    return {
        "version": 9,
        "revision": "v9_grouped_obstacles_gru_20260921",
        "decision_hz": DECISION_HZ,
        "observation_dim": OBSERVATION_DIM,
        "ego_features": list(EGO_FEATURES),
        "ego_motion_features": list(EGO_MOTION_FEATURES),
        "ego_pose_features": list(EGO_POSE_FEATURES),
        "task_features": list(TASK_FEATURES),
        "road_meta_features": list(ROAD_META_FEATURES),
        "road_condition_features": list(ROAD_CONDITION_FEATURES),
        "freespace_condition_features": list(FREESPACE_CONDITION_FEATURES),
        "current_road_condition_features": list(CURRENT_ROAD_CONDITION_FEATURES),
        "left_road_condition_features": list(LEFT_ROAD_CONDITION_FEATURES),
        "right_road_condition_features": list(RIGHT_ROAD_CONDITION_FEATURES),
        "road_meta_source": "20260813164032_mapinfo.csv native columns",
        "road_polyline_names": list(ROAD_POLYLINE_NAMES),
        "road_points_per_polyline": ROAD_POINTS_PER_POLYLINE,
        "road_point_features": list(ROAD_POINT_FEATURES),
        "static_obstacle_count": STATIC_OBSTACLE_COUNT,
        "static_obstacle_features": list(STATIC_OBSTACLE_FEATURES),
        "static_obstacle_type_shape": [STATIC_OBSTACLE_COUNT],
        "obstacle_type_embedding_count": OBSTACLE_TYPE_EMBEDDING_COUNT,
        "dynamic_obstacle_count": DYNAMIC_OBSTACLE_COUNT,
        "dynamic_obstacle_history_steps": DYNAMIC_OBSTACLE_HISTORY_STEPS,
        "dynamic_obstacle_history_seconds": DYNAMIC_OBSTACLE_HISTORY_SECONDS,
        "dynamic_obstacle_future_steps": DYNAMIC_OBSTACLE_FUTURE_STEPS,
        "dynamic_obstacle_future_seconds": DYNAMIC_OBSTACLE_FUTURE_SECONDS,
        "dynamic_obstacle_features": list(DYNAMIC_OBSTACLE_FEATURES),
        "dynamic_obstacle_type_shape": [DYNAMIC_OBSTACLE_COUNT, DYNAMIC_OBSTACLE_HISTORY_STEPS],
        "ego_action_shape": list(EGO_ACTION_SHAPE),
        "ego_action_features": list(EGO_ACTION_FEATURES),
        "ego_action_coordinate": "centerline_frenet_slv",
        "dynamic_obstacle_action_shape": list(DYNAMIC_OBSTACLE_ACTION_SHAPE),
        "dynamic_obstacle_action_features": list(DYNAMIC_OBSTACLE_ACTION_FEATURES),
        "policy_action_dim": POLICY_ACTION_DIM,
        "multitask_actor": True,
        "planning_action_dim": EGO_ACTION_DIM,
        "obstacle_prediction_dim": DYNAMIC_OBSTACLE_ACTION_DIM,
        "preserve_unnormalized_indices": list(PRESERVE_UNNORMALIZED_INDICES),
    }
