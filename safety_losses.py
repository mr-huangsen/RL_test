# 【这个文件是做什么的】
# 这里放离线强化学习阶段使用的“安全约束 loss”。
# BC 阶段不使用这些 loss，BC 只模仿专家轨迹。
#
# 这些 loss 直接检查模型输出的规划路径：
# 1. 是否偏离道路中心线太远；
# 2. 是否跑出左右道路边界；
# 3. 三个车身覆盖圆是否离静态障碍物OBB太近；额外加1000倍重叠深度平方；
# 4. 是否和动态障碍物未来轨迹太近：真实标签优先，缺失时用断开直接梯度的预测。
#
# 当前 v8 模型输出的是 s/l/v：
# - s：沿当前中心线向前走多远；
# - l：离当前中心线左/右偏多远。
# road_center继续使用s/l；v9 road_offroad改为x/y下三个车身圆到边界线段的距离。
# 静态使用圆到OBB的净距离，动态仍使用两方圆半径之和；安全距离单独加入。
# 道路越界不加余量。静态OBB的长沿障碍物heading，宽沿侧向，位置为矩形中心。
#
# 注意：这里不是 reward。reward 是给历史数据里的动作打分；
# safety loss 是训练时直接管 actor 现在输出的路径。

import torch
from .config import VehicleFootprintConfig
from .footprint import vehicle_circles, collision_penalty, body_offroad_loss, circle_obb_clearance

# 2026-09-09：几何计算按整个batch执行，避免逐样本布尔索引触发CUDA同步。
# 不改变loss权重、坐标端点裁剪规则、数据传输或分布式训练配置。

from .feature_layout import (
    DYNAMIC_OBSTACLE_COUNT,
    DYNAMIC_OBSTACLE_FEATURE_COUNT,
    DYNAMIC_OBSTACLE_FEATURES,
    DYNAMIC_OBSTACLE_HISTORY_SLICE,
    DYNAMIC_OBSTACLE_HISTORY_STEPS,
    DYNAMIC_OBSTACLE_FUTURE_STEPS,
    EGO_WAYPOINTS,
    ROAD_POINT_FEATURE_COUNT,
    ROAD_POINTS_PER_POLYLINE,
    ROAD_POLYLINE_NAMES,
    ROAD_POLYLINE_SLICE,
    STATIC_OBSTACLE_COUNT,
    STATIC_OBSTACLE_FEATURE_COUNT,
    STATIC_OBSTACLE_FEATURES,
    STATIC_OBSTACLE_SLICE,
)
from .models import actor_obstacle_output, actor_plan_output


CENTERLINE_INDEX = ROAD_POLYLINE_NAMES.index("centerline_points")
LEFT_BOUNDARY_INDEX = ROAD_POLYLINE_NAMES.index("left_boundary_points")
RIGHT_BOUNDARY_INDEX = ROAD_POLYLINE_NAMES.index("right_boundary_points")
ROAD_FRENET_S_INDEX = 4
ROAD_FRENET_L_INDEX = 5


def _metadata_tensor(metadata, name, device):
    return torch.as_tensor(metadata[name], dtype=torch.float32, device=device)


def _unnormalize_plan(plan_action, metadata):
    center = _metadata_tensor(metadata, "action_center", plan_action.device).reshape(-1)
    scale = _metadata_tensor(metadata, "action_scale", plan_action.device).reshape(-1)
    return (plan_action * scale.view(1, -1) + center.view(1, -1)).view(-1, EGO_WAYPOINTS, 3)


def _unnormalize_obstacle(obstacle_action, metadata):
    center = _metadata_tensor(metadata, "dynamic_obstacle_action_center", obstacle_action.device)
    scale = _metadata_tensor(metadata, "dynamic_obstacle_action_scale", obstacle_action.device)
    return (obstacle_action.view(-1, DYNAMIC_OBSTACLE_COUNT, DYNAMIC_OBSTACLE_FUTURE_STEPS, 2)
            * scale.view(1, 1, 1, 2)
            + center.view(1, 1, 1, 2))


def _road_tensor(raw_observation):
    return raw_observation[:, ROAD_POLYLINE_SLICE].view(
        -1, len(ROAD_POLYLINE_NAMES), ROAD_POINTS_PER_POLYLINE, ROAD_POINT_FEATURE_COUNT)


def _slv_to_xyv_torch(plan_slv, centerline, center_mask):
    """Convert v6 [s,l,v] to [x,y,v] with the current centerline.

    这是训练 loss 里用的 PyTorch 版本。中心线来自 observation，s/l 来自 actor 输出。
    """
    if centerline.shape[1] < 2:
        return plan_slv
    valid = center_mask > 0.5
    # 将有效点按原顺序挪到前面，保持固定张量形状，不使用逐行动态长度索引。
    order = torch.argsort((~valid).to(torch.int32), dim=1, stable=True)
    line = centerline.gather(1, order[..., None].expand(-1, -1, 2))
    count = valid.sum(dim=1)
    delta = line[:, 1:] - line[:, :-1]
    length = torch.linalg.norm(delta, dim=-1).clamp(min=1e-6)
    unit = delta / length[..., None]
    segment_valid = torch.arange(length.shape[1], device=line.device)[None] < (count - 1)[:, None]
    cumulative = torch.cat([torch.zeros_like(length[:, :1]),
                            torch.cumsum(length * segment_valid, dim=1)], dim=1)
    ends = cumulative[:, 1:].masked_fill(~segment_valid, float('inf')).contiguous()
    segment = torch.searchsorted(ends, plan_slv[..., 0].contiguous())
    segment = torch.minimum(segment, (count - 2).clamp(min=0)[:, None])
    local_s = (plan_slv[..., 0] - cumulative.gather(1, segment)).clamp(min=0.0)
    local_s = torch.minimum(local_s, length.gather(1, segment))
    indices = segment[..., None].expand(-1, -1, 2)
    direction = unit.gather(1, indices)
    base = line[:, :-1].gather(1, indices) + local_s[..., None] * direction
    normal = torch.stack([-direction[..., 1], direction[..., 0]], dim=-1)
    xy = base + plan_slv[..., 1:2] * normal
    xy = torch.where((count >= 2)[:, None, None], xy, plan_slv[..., :2])
    return torch.cat([xy, plan_slv[..., 2:3]], dim=-1)


def _masked_mean(values, mask):
    values = values * mask
    return values.sum() / mask.sum().clamp(min=1.0)


def _distance_to_polyline_points(points, line_xy, line_mask):
    # points: [B,T,2], line_xy: [B,P,2], line_mask: [B,P]
    dist = torch.cdist(points, line_xy).masked_fill(line_mask[:, None, :] <= 0.0, 1e6)
    return dist.min(dim=-1).values


def _inside_polygon(points, polygon_xy, polygon_mask):
    # Ray casting point-in-polygon. mask 是离散判断，不追求可导；
    # 真正产生梯度的是后续 outside_mask * distance_loss。
    x, y = points[..., 0:1], points[..., 1:2]
    xi, yi = polygon_xy[:, None, :, 0], polygon_xy[:, None, :, 1]
    xj, yj = xi.roll(1, dims=-1), yi.roll(1, dims=-1)
    valid = polygon_mask > 0.0
    edge_valid = valid & valid.roll(1, dims=1)
    crosses = ((yi > y) != (yj > y)) & edge_valid[:, None]
    denom = yj - yi
    denom = torch.where(denom.abs() < 1e-6, torch.full_like(denom, 1e-6), denom)
    intersect = (xj - xi) * (y - yi) / denom + xi
    inside = ((crosses & (x < intersect)).sum(dim=-1) % 2) != 0
    return inside & (valid.sum(dim=1) >= 3)[:, None]


def _boundary_l_at_plan_s(boundary, boundary_mask, plan_s):
    """Interpolate boundary lateral offset l at every planned s.

    boundary 形状是 [B,P,7]，其中第 4 位是边界点 s，第 5 位是边界点 l。

    小学生版：
    plan 说“我未来第 t 个点在 s=10 米处”。
    这里就在左/右边界上找 s=10 米附近的两个边界点，
    估算这时候边界的 l 是多少。
    """
    if boundary.shape[1] < 2:
        return torch.zeros_like(plan_s), torch.zeros_like(plan_s, dtype=torch.bool)
    valid = boundary_mask > 0.5
    raw_s = boundary[..., ROAD_FRENET_S_INDEX]
    raw_l = boundary[..., ROAD_FRENET_L_INDEX]
    order = torch.argsort(raw_s.masked_fill(~valid, float('inf')), dim=1)
    s_values, l_values = raw_s.gather(1, order), raw_l.gather(1, order)
    sorted_valid = valid.gather(1, order)
    keep = sorted_valid.clone()
    keep[:, 1:] &= (s_values[:, 1:] - s_values[:, :-1]).abs() > 1e-4
    compact = torch.argsort((~keep).to(torch.int32), dim=1, stable=True)
    s_values, l_values = s_values.gather(1, compact), l_values.gather(1, compact)
    count = keep.sum(dim=1)
    first = s_values[:, :1]
    last = s_values.gather(1, (count - 1).clamp(min=0)[:, None])
    query = torch.maximum(torch.minimum(plan_s, last), first)
    retained = torch.arange(s_values.shape[1], device=boundary.device)[None] < count[:, None]
    search_values = s_values.masked_fill(~retained, float('inf')).contiguous()
    upper = torch.searchsorted(search_values, query.contiguous()).clamp(min=1)
    upper = torch.minimum(upper, (count - 1).clamp(min=1)[:, None])
    lower = upper - 1
    s0, s1 = s_values.gather(1, lower), s_values.gather(1, upper)
    l0, l1 = l_values.gather(1, lower), l_values.gather(1, upper)
    ratio = (query - s0) / (s1 - s0).clamp(min=1e-4)
    result = torch.where((count >= 2)[:, None], l0 + ratio * (l1 - l0), torch.zeros_like(plan_s))
    in_range = (count >= 2)[:, None] & (plan_s >= first) & (plan_s <= last)
    return result, in_range


def trajectory_safety_loss(actor_output, raw_observation, metadata,
                           dynamic_obstacle_masks=None,
                           centerline_free_m=0.5,
                           static_safe_margin=None,
                           dynamic_safe_distance=None,
                           dynamic_obstacle_targets=None,
                           footprint_config=None):
    """Return total unweighted safety loss parts for one actor batch.

    返回的每一项还没有乘外部权重。TD3+BC/IQL 可以各自决定权重多大。
    dynamic_obstacle_targets 是归一化后的真实未来 x/y，与预测监督使用同一份标签。
    dynamic_obstacle_masks 标记每个未来时刻是否有真实标签；无标签时使用预测补充。
    补充预测只提供固定的碰撞参考，不接收本碰撞项通过参考轨迹传回的梯度。
    共享编码器仍可受规划梯度影响；这里不隔离规划使用的预测中间特征。
    """
    if static_safe_margin is not None or dynamic_safe_distance is not None:
        raise ValueError("V9 uses VehicleFootprintConfig.safety_margin_m; old point-distance thresholds are not supported")
    footprint_config = footprint_config or VehicleFootprintConfig()
    road = _road_tensor(raw_observation)
    center = road[:, CENTERLINE_INDEX, :, :2]
    center_mask = road[:, CENTERLINE_INDEX, :, ROAD_POINT_FEATURE_COUNT - 1]
    plan = _unnormalize_plan(actor_plan_output(actor_output), metadata)
    coordinate = metadata.get("action_coordinate") or metadata.get(
        "observation_layout", {}).get("ego_action_coordinate")
    plan_slv = plan
    if coordinate == "centerline_frenet_slv":
        plan = _slv_to_xyv_torch(plan, center, center_mask)
    plan_xy = plan[..., :2]
    body_centers, body_radius = vehicle_circles(plan, footprint_config)
    left = road[:, LEFT_BOUNDARY_INDEX]
    left_mask = road[:, LEFT_BOUNDARY_INDEX, :, ROAD_POINT_FEATURE_COUNT - 1]
    right = road[:, RIGHT_BOUNDARY_INDEX]
    right_mask = road[:, RIGHT_BOUNDARY_INDEX, :, ROAD_POINT_FEATURE_COUNT - 1]

    if coordinate == "centerline_frenet_slv":
        plan_l = plan_slv[..., 1]
        has_center = (center_mask.sum(dim=1) > 1).float()[:, None]
        centerline = _masked_mean(
            torch.relu(plan_l.abs() - float(centerline_free_m)).pow(2),
            has_center.expand_as(plan_l))

    else:
        center_dist = _distance_to_polyline_points(plan_xy, center, center_mask)
        has_center = (center_mask.sum(dim=1) > 0).float()[:, None]
        centerline = _masked_mean(
            torch.relu(center_dist - float(centerline_free_m)).pow(2),
            has_center.expand_as(center_dist))


    # v9越界以整车三个圆为准；中心线项仍保持原来的参考点l监督。
    offroad, coverage_skipped = body_offroad_loss(
        body_centers, body_radius, left[..., :2], left_mask, right[..., :2], right_mask,
        footprint_config.safety_margin_m)
    static = raw_observation[:, STATIC_OBSTACLE_SLICE].view(
        -1, STATIC_OBSTACLE_COUNT, STATIC_OBSTACLE_FEATURE_COUNT)
    static_xy = static[..., :2]
    static_mask = static[..., STATIC_OBSTACLE_FEATURE_COUNT - 1]
    static_size = static[..., [STATIC_OBSTACLE_FEATURES.index("length"),
                               STATIC_OBSTACLE_FEATURES.index("width")]]
    static_heading = static[..., [STATIC_OBSTACLE_FEATURES.index("heading_cos"),
                                  STATIC_OBSTACLE_FEATURES.index("heading_sin")]]
    clearance = circle_obb_clearance(body_centers, body_radius, static_xy,
                                     static_heading, static_size)
    # 净距离已扣除车身几何半径，因此radius_sum传0；安全余量仍独立参与公式。
    # 每个时刻/障碍物取三个车身圆中最严重的惩罚，原有mask和平均方式不变。
    static_excess = collision_penalty(clearance, 0.0,
                                     footprint_config.safety_margin_m, static=True).amax(dim=2)
    static_loss = _masked_mean(static_excess, static_mask[:, None, :].expand_as(static_excess))

    obstacle_pred = _unnormalize_obstacle(actor_obstacle_output(actor_output).detach(), metadata)
    compare_steps = min(plan_xy.shape[1], obstacle_pred.shape[2])
    # 历史中至少有一帧有效，才是真实存在的障碍物槽位；不能惩罚补零的空槽位。
    history = raw_observation[:, DYNAMIC_OBSTACLE_HISTORY_SLICE].view(
        -1, DYNAMIC_OBSTACLE_COUNT, DYNAMIC_OBSTACLE_HISTORY_STEPS,
        DYNAMIC_OBSTACLE_FEATURE_COUNT)
    exists = (history[..., -1] > 0.5).any(dim=-1)
    reference = obstacle_pred[:, :, :compare_steps, :]
    if dynamic_obstacle_targets is not None:
        if dynamic_obstacle_masks is None:
            raise ValueError("Real future targets require dynamic_obstacle_masks")
        truth = _unnormalize_obstacle(dynamic_obstacle_targets.detach(), metadata)[:, :, :compare_steps, :]
        truth_valid = dynamic_obstacle_masks.to(plan_xy.device).view(
            -1, DYNAMIC_OBSTACLE_COUNT, DYNAMIC_OBSTACLE_FUTURE_STEPS)[:, :, :compare_steps] > 0.5
        reference = torch.where(truth_valid[..., None], truth, reference)
    history_valid = history[..., -1] > 0.5
    frame_index = torch.arange(history.shape[2], device=history.device)[None, None]
    last_index = torch.where(history_valid, frame_index, -1).amax(dim=-1).clamp(min=0)
    latest = history.gather(2, last_index[..., None, None].expand(-1, -1, 1, history.shape[-1])).squeeze(2)
    dyn_radius = 0.5 * torch.linalg.vector_norm(latest[..., [DYNAMIC_OBSTACLE_FEATURES.index("length"),
                                                          DYNAMIC_OBSTACLE_FEATURES.index("width")]].clamp(min=0), dim=-1)
    dyn_dist = torch.linalg.vector_norm(
        body_centers[:, None, :compare_steps] - reference[:, :, :, None], dim=-1)
    dyn_penalty = collision_penalty(dyn_dist, body_radius + dyn_radius[:, :, None, None],
                                    footprint_config.safety_margin_m).amax(dim=-1)
    dyn_mask = exists[..., None].expand_as(dyn_penalty).to(dyn_penalty.dtype)
    dynamic_collision = _masked_mean(dyn_penalty, dyn_mask)

    total = centerline + offroad + static_loss + dynamic_collision
    return total, {
        "road_center": centerline,
        "road_offroad": offroad,
        "static_obstacle": static_loss,
        "dynamic_collision": dynamic_collision,
        "road_coverage_skipped_fraction": coverage_skipped,
    }
