# 【最新修改：2026-11-04】方式A：原单帧奖励+未来8秒真实行驶轨迹质量；next仍为0.1秒后。
# 数据构建批量调用trajectory_rewards.score_episode，GPU计算圆/OBB、完整车身越界、
# 中间时刻自适应插值及时间窗口聚合；CSV和ID匹配保留CPU。原NumPy计算注释保留。
# trajectory_各项：速度/加速度/中心线/安全净空按时间平均，碰撞取8秒最大，越界兼顾比例与事件。
# 动态目标使用同一时刻真实记录，静态两端并集；覆盖不完整的8秒样本排除并记录原因。
# compute_reward仍是单帧兼容API（环境短步没有真实8秒上下文），其几何也使用张量设备。
# 【历史修改：2026-10-27】
# 1. 下一帧有符号车速与该帧限速相差<=0.1m/s，奖励+0.1；否则按总偏差每0.1扣0.1。
# 2. 下一帧正向加速度a>1m/s²，按(a-1)线性扣分；负加速度本次不罚。
# 3. 当前帧自车三个圆对全部有效障碍物OBB：净空c，安全距离m独立加入，
#    扣分=obstacle权重*[relu(m-c)^2+1000*relu(-c)^2]，逐障碍物取最严重圆再平均。
#    第二项拆到collision日志；几何接触c=0不产生重叠项，c<0时惩罚连续快速增加。
#    公式与现有静态safety loss一致；本次不更改safety_losses.py中的动态损失。
# 4. 下一帧四角及四条车身边必须都在道路多边形内，接触边界允许，穿出则offroad。
# 5. 原progress/overspeed/curvature/smoothness计算和计分注释保留，已不参与总reward。
# 【用途】数据构建和环境诊断调用；只计算单帧奖励，不扫描未来8秒的碰撞。
# current.obstacles_local为当前自车局部[x,y,cos_heading,sin_heading,length,width]。
# following.road_polygon_local使用下一帧自车局部系；两帧各自以车辆原点/航向0判断。
# 缺少这些几何或加速度时明确报错，不能回退为原来的点距离/参考点判断。
#
# 【你需要直接运行它吗】
# 不需要。dataset.py 构建离线数据、env.py 模拟一步时会调用 compute_reward。
# 各项权重放在 config.py 的 RewardConfig 中。
#
# 【重要提醒】
# reward 不是安全证明。不要只追求总分变大，要同时检查碰撞、越界和危险距离。
# 改公式或权重后必须重建 NPZ；新旧 reward 数据不能直接混合训练或比较。

import numpy as np

from .config import RewardConfig, VehicleFootprintConfig
# from .geometry import trajectory_geometry  # 原曲率/平滑奖励已停用。


# 下方NumPy几何函数保留为CPU参考实现，供GPU一致性测试使用；正式奖励不重复执行它们。
def _vehicle_corners(footprint):
    """按车辆实际参考点给出局部四角，长边沿x，不把安全距离加到车身上。"""
    front, rear, half_width = (footprint.front_to_reference_m,
                               footprint.rear_to_reference_m, footprint.width_m / 2)
    return np.array([[front, half_width], [front, -half_width],
                     [-rear, -half_width], [-rear, half_width]], dtype=np.float64)


def _points_covered_by_polygon(points, polygon):
    """射线法+边界点判定，边界接触算在道路内；道路polygon必须简单且无孔。"""
    start, end = polygon, np.roll(polygon, -1, axis=0)
    edge = end - start
    relative = points[:, None] - start[None]
    cross = edge[None, :, 0] * relative[..., 1] - edge[None, :, 1] * relative[..., 0]
    tolerance = 1e-8
    between = ((relative * (points[:, None] - end[None])).sum(axis=-1) <= tolerance ** 2)
    on_boundary = ((np.abs(cross) <= tolerance * np.maximum(np.linalg.norm(edge, axis=-1), 1))
                   & between).any(axis=1)
    x, y = points[:, 0:1], points[:, 1:2]
    crossing = (start[None, :, 1] > y) != (end[None, :, 1] > y)
    dy = edge[:, 1]
    safe_dy = np.where(np.abs(dy) > 1e-12, dy, 1.0)
    intersect_x = start[None, :, 0] + edge[None, :, 0] * (y - start[None, :, 1]) / safe_dy[None]
    return on_boundary | ((crossing & (x < intersect_x)).sum(axis=1) % 2 == 1)


def _body_offroad(polygon, footprint):
    """四角及车身边完整包含判断，避免凹道路中四角在内但边缘穿出的漏检。"""
    polygon = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
    if len(polygon) < 3 or not np.isfinite(polygon).all():
        return True
    corners = _vehicle_corners(footprint)
    if not _points_covered_by_polygon(corners, polygon).all():
        return True
    # 将每条车身边按它和道路边界的交点切成小段，检查各段中点。
    # 这样边界相切/共线仍允许，穿过凹口则不会被四角测试漏掉。
    starts, edges = polygon, np.roll(polygon, -1, axis=0) - polygon
    cross2 = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    for first, last in zip(corners, np.roll(corners, -1, axis=0)):
        direction = last - first
        denominator = cross2(direction, edges)
        relative = starts - first
        nonparallel = np.abs(denominator) > 1e-12
        safe_denominator = np.where(nonparallel, denominator, 1.0)
        along = cross2(relative, edges) / safe_denominator
        across = cross2(relative, direction) / safe_denominator
        intersects = nonparallel & (along >= 0) & (along <= 1) & (across >= 0) & (across <= 1)
        collinear = (~nonparallel) & (np.abs(cross2(relative, direction)) <= 1e-8)
        endpoints = np.concatenate((starts[collinear], (starts + edges)[collinear]))
        parallel_t = ((endpoints - first) @ direction) / np.dot(direction, direction)
        cuts = np.unique(np.r_[0.0, 1.0, along[intersects], np.clip(parallel_t, 0, 1)])
        midpoints = first + ((cuts[:-1] + cuts[1:]) / 2)[:, None] * direction
        if not _points_covered_by_polygon(midpoints, polygon).all():
            return True
    return False


def _obstacle_penalties(obstacles, footprint):
    """NumPy整批复现footprint.circle_obb_clearance；不在每个数据帧启动PyTorch。"""
    objects = np.asarray(obstacles, dtype=np.float64).reshape(-1, 6)
    if not len(objects):
        return 0.0, 0.0, False
    if not np.isfinite(objects).all() or np.any(objects[:, 4:6] < 0):
        raise ValueError("Reward obstacle geometry must be finite with non-negative length/width")
    part = (footprint.front_to_reference_m + footprint.rear_to_reference_m) / 3
    centers = np.zeros((3, 2), dtype=np.float64)
    centers[:, 0] = (np.arange(3) + 0.5) * part - footprint.rear_to_reference_m
    radius = np.hypot(footprint.width_m / 2, part / 2)
    relative = centers[:, None] - objects[None, :, :2]
    c, s = objects[:, 2], objects[:, 3]
    local = np.stack((relative[..., 0] * c + relative[..., 1] * s,
                      -relative[..., 0] * s + relative[..., 1] * c), axis=-1)
    q = np.abs(local) - objects[None, :, 4:6] / 2
    clearance = (np.linalg.norm(np.maximum(q, 0), axis=-1)
                 + np.minimum(q.max(axis=-1), 0) - radius).min(axis=0)
    buffer_penalty = np.maximum(footprint.safety_margin_m - clearance, 0) ** 2
    overlap_penalty = np.maximum(-clearance, 0) ** 2
    return float(buffer_penalty.mean()), float(overlap_penalty.mean()), bool((clearance < 0).any())


# 【停用的原单帧NumPy入口，注释保留供对照；下方使用同义GPU实现】
# def compute_reward(current, following, trajectory, completed=False, config=None, footprint_config=None):
#     config = config or RewardConfig()
#     footprint = footprint_config or VehicleFootprintConfig()
#     speed = float(following["speed"])
#     speed_limit = float(following["speed_limit"])
#     acceleration = float(following["acceleration"])
#     if not np.isfinite([speed, speed_limit, acceleration]).all() or speed_limit < 0:
#         raise ValueError("Reward speed/limit/acceleration must be finite; speed limit must be non-negative")
#     speed_error = abs(speed - speed_limit)
#     speed_term = (config.speed_match_reward
#                   if speed_error <= config.speed_tolerance_mps + 1e-9
#                   else -config.speed_error_penalty_per_mps * speed_error)
#     acceleration_excess = max(acceleration - config.acceleration_threshold_mps2, 0.0)
#     danger, overlap, collision = _obstacle_penalties(current["obstacles_local"], footprint)
#     offroad = _body_offroad(following["road_polygon_local"], footprint)
    # displacement = np.array([following["x"] - current["x"], following["y"] - current["y"]])
    # 不寻找道路最近点；只计算车辆沿自己当前朝向前进了多少米。
    # progress = float(displacement.dot([np.cos(current["yaw"]), np.sin(current["yaw"])]))
    # overspeed = max(abs(float(following["speed"])) - float(following["speed_limit"]), 0.0)
    # minimum_distance = float(current.get("minimum_obstacle_distance", np.inf))
    # danger = max(config.danger_distance - minimum_distance, 0.0)
    # offroad = not bool(following.get("inside_road", True))
    # collision = minimum_distance < float(current.get("collision_distance", 0.6))
#     lane_deviation = abs(float(following.get("lane_deviation", current.get("lane_deviation", 0.0))))
#     lane_deviation_excess = max(lane_deviation - float(config.lane_deviation_free_m), 0.0)
    # _, curvature, lateral_accel = trajectory_geometry(trajectory)
    # curvature_violation = float(np.mean(np.maximum(np.abs(curvature) - config.max_curvature, 0.0)))
    # delta = np.diff(np.vstack([np.zeros((1, 2)), np.asarray(trajectory)[:, :2]]), axis=0)
    # smoothness = float(np.mean(np.linalg.norm(np.diff(delta, axis=0), axis=1))) if len(delta) > 1 else 0.0
#     terms = {
        # "progress": config.progress * progress,
        # "overspeed": -config.overspeed * overspeed,
#         "speed": float(speed_term),
#         "acceleration": -config.acceleration_penalty * acceleration_excess,
#         "obstacle": -config.obstacle * danger,
#         "offroad": -config.offroad * float(offroad),
        # "collision": -config.collision * float(collision),  # 旧固定碰撞扣分停用。
#         "collision": -config.obstacle * config.collision * overlap,
#         "lane_deviation": -config.lane_deviation * lane_deviation_excess ** 2,
        # "curvature": -config.curvature * curvature_violation,
        # "smoothness": -config.smoothness * smoothness,
#         "completion": config.completion * float(completed),
#     }
#     return float(sum(terms.values())), terms, bool(collision), bool(offroad)


def compute_reward(current, following, trajectory, completed=False, config=None, footprint_config=None, device="auto"):
    """单帧兼容入口；数据构建的完整8秒评分由score_episode批量计算以避免重复80次。"""
    from .trajectory_rewards import score_transition
    return score_transition(current, following, completed, config or RewardConfig(),
                            footprint_config or VehicleFootprintConfig(), device)
