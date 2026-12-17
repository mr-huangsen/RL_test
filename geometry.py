# 【这个文件是做什么的】
# 这是坐标和轨迹几何工具箱：角度归一化、全局/自车坐标互转、中心线 s/l 坐标转换、
# 完整道路边界的点在多边形判断、轨迹曲率、横向加速度和 ADE/FDE 都在这里计算。
#
# 【你需要直接运行它吗】
# 不需要。dataset.py、env.py、rewards.py 和 baselines.py 会导入这些函数。
#
# 【为什么不能随便改】
# 坐标正负号一旦写反，模型可能把左当右、把后退当前进，而且程序未必报错。
# 修改后至少运行：
# cd ~/workspace/RL && source .venv/bin/activate
# pytest -q tests/test_geometry.py
# 这里主要使用 NumPy 和 CPU，不负责训练。

import numpy as np


def wrap_angle(angle):
    return (np.asarray(angle) + np.pi) % (2.0 * np.pi) - np.pi


def global_to_ego(points_xy, ego_x, ego_y, ego_yaw):
    points = np.asarray(points_xy, dtype=np.float64)
    delta = points - np.array([ego_x, ego_y], dtype=np.float64)
    c, s = np.cos(ego_yaw), np.sin(ego_yaw)
    rotation = np.array([[c, s], [-s, c]])
    return delta.dot(rotation.T)


def ego_to_global(points_xy, ego_x, ego_y, ego_yaw):
    points = np.asarray(points_xy, dtype=np.float64)
    c, s = np.cos(ego_yaw), np.sin(ego_yaw)
    rotation = np.array([[c, -s], [s, c]])
    return points.dot(rotation.T) + np.array([ego_x, ego_y])


def _polyline_segments(centerline_xy):
    """Return segment vectors, lengths and cumulative s for a centerline.

    小学生版：把中心线看成一节一节小木棍，这里算每根木棍的方向和长度。
    """
    centerline = np.asarray(centerline_xy, dtype=np.float64)
    if centerline.ndim != 2 or centerline.shape[1] != 2 or len(centerline) < 2:
        return centerline, None, None, None
    delta = centerline[1:] - centerline[:-1]
    length = np.linalg.norm(delta, axis=1)
    valid = length > 1e-6
    if not np.any(valid):
        return centerline, None, None, None
    start = centerline[:-1][valid]
    delta = delta[valid]
    length = length[valid]
    unit = delta / length[:, None]
    cumulative = np.concatenate([[0.0], np.cumsum(length)])
    cumulative = cumulative[:-1]
    return start, unit, length, cumulative


def xy_to_frenet(points_xy, centerline_xy):
    """Project x/y points onto a centerline and return [s,l].

    s：沿中心线向前走了多少米。
    l：离中心线左/右偏了多少米，按中心线前进方向，左侧为正。
    """
    points = np.asarray(points_xy, dtype=np.float64)
    original_shape = points.shape[:-1]
    points = points.reshape(-1, 2)
    start, unit, length, cumulative = _polyline_segments(centerline_xy)
    if unit is None:
        raise ValueError("centerline needs at least two different points for s/l projection")
    relative = points[:, None, :] - start[None, :, :]
    along = np.sum(relative * unit[None, :, :], axis=2)
    clipped = np.clip(along, 0.0, length[None, :])
    projection = start[None, :, :] + clipped[..., None] * unit[None, :, :]
    distance2 = np.sum((points[:, None, :] - projection) ** 2, axis=2)
    best = np.argmin(distance2, axis=1)
    best_projection = projection[np.arange(len(points)), best]
    best_unit = unit[best]
    best_s = cumulative[best] + clipped[np.arange(len(points)), best]
    offset = points - best_projection
    # 二维叉乘 unit x offset。左侧为正，右侧为负。
    best_l = best_unit[:, 0] * offset[:, 1] - best_unit[:, 1] * offset[:, 0]
    return np.stack([best_s, best_l], axis=1).reshape(original_shape + (2,))


def frenet_to_xy(frenet_sl, centerline_xy):
    """Convert [s,l] points back to x/y using the same centerline.

    如果 s 超过中心线长度，会夹到中心线末端再加 l，避免末端数字乱飞。
    """
    frenet = np.asarray(frenet_sl, dtype=np.float64)
    original_shape = frenet.shape[:-1]
    frenet = frenet.reshape(-1, 2)
    start, unit, length, cumulative = _polyline_segments(centerline_xy)
    if unit is None:
        raise ValueError("centerline needs at least two different points for s/l conversion")
    segment_end_s = cumulative + length
    s_value = frenet[:, 0]
    segment = np.searchsorted(segment_end_s, s_value, side="left")
    segment = np.clip(segment, 0, len(length) - 1)
    local_s = np.clip(s_value - cumulative[segment], 0.0, length[segment])
    base = start[segment] + local_s[:, None] * unit[segment]
    normal_left = np.stack([-unit[segment, 1], unit[segment, 0]], axis=1)
    xy = base + frenet[:, 1:2] * normal_left
    return xy.reshape(original_shape + (2,))


def slv_to_xyv(trajectory_slv, centerline_xy):
    """Convert a trajectory [s,l,v] to [x,y,v]."""
    trajectory = np.asarray(trajectory_slv, dtype=np.float64)
    xy = frenet_to_xy(trajectory[..., :2], centerline_xy)
    return np.concatenate([xy, trajectory[..., 2:3]], axis=-1)


def point_in_polygon(point_xy, polygon_xy):
    """Return True when a 2-D point is inside a polygon, using the ray-crossing rule."""
    point = np.asarray(point_xy, dtype=np.float64)
    polygon = np.asarray(polygon_xy, dtype=np.float64)
    if polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3:
        return False
    x, y = point
    x1, y1 = polygon[:, 0], polygon[:, 1]
    x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
    crosses_height = (y1 > y) != (y2 > y)
    denominator = np.where(np.abs(y2 - y1) < 1e-12, 1e-12, y2 - y1)
    crossing_x = (x2 - x1) * (y - y1) / denominator + x1
    return bool(np.count_nonzero(crosses_height & (x < crossing_x)) % 2)


def trajectory_geometry(waypoints, dt=0.2, minimum_segment_length=0.02):
    """Return heading, curvature and lateral acceleration for [x,y,v] points.

    Curvature is undefined when the vehicle barely moves. Segment pairs containing less than
    two centimetres of travel are therefore reported as zero curvature instead of amplifying
    millimetre-level position noise into enormous values.
    """
    trajectory = np.asarray(waypoints, dtype=np.float64)
    xy = np.vstack([np.zeros((1, 2)), trajectory[:, :2]])
    delta = np.diff(xy, axis=0)
    heading = np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))
    ds = np.linalg.norm(delta, axis=1)
    curvature = np.zeros(len(trajectory), dtype=np.float64)
    if len(trajectory) > 1:
        average_ds = (ds[1:] + ds[:-1]) * 0.5
        valid = (ds[1:] >= minimum_segment_length) & (ds[:-1] >= minimum_segment_length)
        angle_change = wrap_angle(np.diff(heading))
        curvature[1:][valid] = angle_change[valid] / average_ds[valid]
        valid_indices = np.where(valid)[0]
        if len(valid_indices):
            curvature[0] = curvature[valid_indices[0] + 1]
    lateral_accel = trajectory[:, 2] ** 2 * curvature
    return heading, curvature, lateral_accel


def trajectory_metrics(predicted, target):
    predicted = np.asarray(predicted)
    target = np.asarray(target)
    distance = np.linalg.norm(predicted[..., :2] - target[..., :2], axis=-1)
    return {
        "ade": float(np.mean(distance)),
        "fde": float(np.mean(distance[..., -1])),
        "speed_mae": float(np.mean(np.abs(predicted[..., 2] - target[..., 2]))),
    }
