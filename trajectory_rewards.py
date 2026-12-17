# 【2026-11-04：方式A的8秒轨迹质量评分，供rewards.py和dataset.py内部调用】
# CSV/ID匹配在CPU；位置/航向插值、圆-OBB净空、四角/车边越界、时域聚合在GPU张量上计算。
# 不使用模型预测的障碍物轨迹。每个记录包含同期真实ego姿态、道路及全部障碍物。
# 静态对象取区间两端记录的并集；动态对象按唯一(type,id)在两端匹配并插值。
# 无法确认的风险只禁用RL，不丢弃专家轨迹和可用的预测标签。
# 可用--reward-device cpu调试；auto在CUDA可用时使用CUDA。没有训练或优化器操作。
import numpy as np
import torch

from .footprint import circle_obb_clearance
from .tracking import pair_objects, prepare_frames

REVISION = "v91_object_quality_20261217"
BASE_NAMES = ("acceleration", "collision", "completion", "lane_deviation", "obstacle", "offroad", "speed")
QUALITY_NAMES = tuple("trajectory_" + key for key in BASE_NAMES if key != "completion") + ("trajectory_offroad_any",)
TERM_NAMES = tuple(sorted(BASE_NAMES + QUALITY_NAMES))


def resolve_reward_device(requested):
    device = torch.device("cuda" if requested == "auto" and torch.cuda.is_available()
                          else "cpu" if requested == "auto" else requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA reward device requested but CUDA is unavailable")
    return device


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _covered(points, polygon, count):
    """整批点在简单无孔多边形内或边界上；支持补零多边形。"""
    n, p, _ = polygon.shape
    index = torch.arange(p, device=polygon.device)[None].expand(n, -1)
    valid = index < count[:, None]
    following = torch.where(index + 1 < count[:, None], index + 1, 0)
    end = polygon.gather(1, following[..., None].expand(-1, -1, 2))
    edge = end - polygon
    relative = points[:, :, None] - polygon[:, None]
    cross = _cross(edge[:, None], relative)
    on = ((cross.abs() <= 1e-8 * torch.linalg.vector_norm(edge, dim=-1).clamp(min=1)[:, None])
          & ((relative * (points[:, :, None] - end[:, None])).sum(-1) <= 1e-16) & valid[:, None]).any(-1)
    x, y = points[..., 0:1], points[..., 1:2]
    dy = edge[..., 1]
    dy = torch.where(dy.abs() > 1e-12, dy, torch.ones_like(dy))
    intersection = polygon[:, None, :, 0] + edge[:, None, :, 0] * (y - polygon[:, None, :, 1]) / dy[:, None]
    crossing = ((polygon[:, None, :, 1] > y) != (end[:, None, :, 1] > y)) & valid[:, None]
    return on | ((crossing & (x < intersection)).sum(-1).remainder(2).bool())


def body_offroad_tensor(polygon, count, footprint):
    """GPU版完整车身包含检查：四角和被交点切分后的车边中点均需在路内。"""
    n, p, _ = polygon.shape
    corners = polygon.new_tensor([[footprint.front_to_reference_m, footprint.width_m/2],
                                  [footprint.front_to_reference_m, -footprint.width_m/2],
                                  [-footprint.rear_to_reference_m, -footprint.width_m/2],
                                  [-footprint.rear_to_reference_m, footprint.width_m/2]])
    index = torch.arange(p, device=polygon.device)[None].expand(n, -1)
    mask = index < count[:, None]
    following = torch.where(index + 1 < count[:, None], index + 1, 0)
    end = polygon.gather(1, following[..., None].expand(-1, -1, 2))
    edge = end - polygon
    direction = corners.roll(-1, 0) - corners
    relative = polygon[:, None] - corners[None, :, None]
    denominator = _cross(direction[None, :, None], edge[:, None])
    nonparallel = denominator.abs() > 1e-12
    safe = torch.where(nonparallel, denominator, 1)
    along = _cross(relative, edge[:, None]) / safe
    across = _cross(relative, direction[None, :, None]) / safe
    intersection = nonparallel & mask[:, None] & (along >= 0) & (along <= 1) & (across >= 0) & (across <= 1)
    collinear = ~nonparallel & mask[:, None] & (_cross(relative, direction[None, :, None]).abs() <= 1e-8)
    length2 = direction.square().sum(-1)[None, :, None]
    t0 = (relative * direction[None, :, None]).sum(-1) / length2
    t1 = ((end[:, None] - corners[None, :, None]) * direction[None, :, None]).sum(-1) / length2
    cuts = torch.cat((polygon.new_zeros(n, 4, 1), polygon.new_ones(n, 4, 1),
                      torch.where(intersection, along, 1),
                      torch.where(collinear, t0.clamp(0, 1), 1),
                      torch.where(collinear, t1.clamp(0, 1), 1)), dim=-1).sort(-1).values
    mid = corners[None, :, None] + ((cuts[..., :-1]+cuts[..., 1:])/2)[..., None] * direction[None, :, None]
    return ~((count >= 3) & _covered(corners[None].expand(n, -1, -1), polygon, count).all(-1)
             & _covered(mid.flatten(1, 2), polygon, count).all(-1))


def frame_scores(objects, object_mask, polygon, count, scalars, footprint, config):
    """各张量位于同一设备；scalars为speed/limit/acceleration/lane_deviation。"""
    part = (footprint.front_to_reference_m + footprint.rear_to_reference_m)/3
    centers = objects.new_zeros(objects.shape[0], 1, 3, 2)
    centers[:, 0, :, 0] = (torch.arange(3, device=objects.device, dtype=objects.dtype)+.5)*part-footprint.rear_to_reference_m
    radius = np.hypot(footprint.width_m/2, part/2)
    clearance = circle_obb_clearance(centers, radius, objects[..., :2], objects[..., 2:4], objects[..., 4:6])[:, 0].amin(1)
    clearance = clearance.masked_fill(~object_mask, float("inf"))
    near = (footprint.safety_margin_m-clearance).clamp(min=0).square()
    overlap = (-clearance).clamp(min=0).square()
    error = (scalars[:, 0]-scalars[:, 1]).abs()
    speed = torch.where(error <= config.speed_tolerance_mps+1e-9,
                        error.new_tensor(config.speed_match_reward), -config.speed_error_penalty_per_mps*error)
    divisor = object_mask.sum(-1).clamp(min=1)
    return dict(speed=speed, acceleration=-config.acceleration_penalty*(scalars[:, 2]-config.acceleration_threshold_mps2).clamp(min=0),
                lane_deviation=-config.lane_deviation*(scalars[:, 3].abs()-config.lane_deviation_free_m).clamp(min=0).square(),
                near_mean=near.sum(-1)/divisor, overlap_mean=overlap.sum(-1)/divisor,
                near_worst=near.amax(-1), overlap_worst=overlap.amax(-1),
                offroad=body_offroad_tensor(polygon, count, footprint).to(objects.dtype))


def _pack_frames(frames, device):
    p = max(3, max(len(frame["road_polygon_local"]) for frame in frames))
    m = max(1, max(len(frame["obstacles_local"]) for frame in frames))
    polygon = np.zeros((len(frames), p, 2)); count = np.zeros(len(frames), dtype=np.int64)
    objects = np.zeros((len(frames), m, 6)); mask = np.zeros((len(frames), m), dtype=bool)
    scalars = np.empty((len(frames), 4))
    for i, frame in enumerate(frames):
        line = np.asarray(frame["road_polygon_local"], dtype=float).reshape(-1, 2)
        obs = np.asarray(frame["obstacles_local"], dtype=float).reshape(-1, 6)
        scalar = [frame["speed"], frame["speed_limit"], frame["acceleration"], frame.get("lane_deviation", 0)]
        if not np.isfinite(line).all() or not np.isfinite(obs).all() or not np.isfinite(scalar).all() or np.any(obs[:, 4:] < 0) or scalar[1] < 0:
            raise ValueError("Nonfinite or invalid reward geometry/speed/acceleration")
        polygon[i, :len(line)] = line; count[i] = len(line)
        objects[i, :len(obs)] = obs; mask[i, :len(obs)] = True; scalars[i] = scalar
    return tuple(torch.as_tensor(value, device=device) for value in (objects, mask, polygon, count, scalars))


def _rotate(points, yaw):
    c, s = yaw.cos(), yaw.sin()
    return torch.stack((points[..., 0]*c-points[..., 1]*s, points[..., 0]*s+points[..., 1]*c), -1)


def _interval_scores(frames, config, footprint, device, dt):
    """一批相邻真实帧之间，按相对位移和转角自适应细分；所有插值/几何在GPU。"""
    first, last = frames[:-1], frames[1:]
    pairs = [pair_objects(a, b, footprint) for a, b in zip(first, last)]
    m = max(1, max(len(pair[0]) for pair in pairs)); n = len(first)
    a = np.zeros((n, m, 5)); b = np.zeros_like(a); mask = np.zeros((n, m), bool)
    for i, (start, end, _) in enumerate(pairs):
        a[i, :len(start)] = start; b[i, :len(end)] = end; mask[i, :len(start)] = True
    a, b = torch.as_tensor(a, device=device), torch.as_tensor(b, device=device)
    mask = torch.as_tensor(mask, device=device)
    pose0 = torch.tensor([[f["x"], f["y"], f["yaw"]] for f in first], device=device, dtype=torch.float64)
    pose1 = torch.tensor([[f["x"], f["y"], f["yaw"]] for f in last], device=device, dtype=torch.float64)
    wrap = lambda angle: torch.atan2(angle.sin(), angle.cos())
    ego_angle = wrap(pose1[:, 2]-pose0[:, 2]); object_angle = wrap(b[..., 2]-a[..., 2])
    # 含车身/OBB转动引起的扫掠位移，不能只看中心点位移。
    own_radius = np.hypot(max(footprint.front_to_reference_m, footprint.rear_to_reference_m), footprint.width_m/2)
    object_radius = torch.linalg.vector_norm(torch.maximum(a[..., 3:], b[..., 3:]), dim=-1)/2
    motion = (torch.linalg.vector_norm(pose1[:, :2]-pose0[:, :2], dim=-1)+own_radius*ego_angle.abs()
              + ((torch.linalg.vector_norm(b[..., :2]-a[..., :2], dim=-1)+object_radius*object_angle.abs())*mask).amax(-1))
    needed = torch.ceil(motion/config.trajectory_max_motion_m).long().clamp(min=config.trajectory_min_substeps)
    within_limit = needed <= config.trajectory_max_substeps
    needed = needed.clamp(max=config.trajectory_max_substeps)
    steps = int(needed.max().item())  # 每批一次标量同步，避免逐帧GPU同步。
    index = torch.arange(steps, device=device)[None]
    used = index < needed[:, None]
    u = ((index+1)/needed[:, None]).clamp(max=1)
    pose = pose0[:, None]+u[..., None]*(pose1-pose0)[:, None]
    yaw = pose0[:, None, 2]+u*ego_angle[:, None]
    ob = a[:, None]+u[:, :, None, None]*(b-a)[:, None]
    heading = a[:, None, :, 2]+u[:, :, None]*object_angle[:, None]-yaw[:, :, None]
    xy = _rotate(ob[..., :2]-pose[..., None, :2], -yaw[..., None])
    objects = torch.cat((xy, heading.cos()[..., None], heading.sin()[..., None], ob[..., 3:]), -1)
    _, _, polygon, count, scalar1 = _pack_frames(last, device)
    scalar0 = torch.tensor([[f["speed"], f["speed_limit"], f["acceleration"], f.get("lane_deviation", 0)] for f in first], device=device, dtype=torch.float64)
    scalars = scalar0[:, None]+u[..., None]*(scalar1-scalar0)[:, None]
    # 限速是离散路段属性，不把两个路段的限速人为插值为不存在的中间限速。
    scalars[..., 1] = torch.where(u >= 1, scalar1[:, None, 1], scalar0[:, None, 1])
    # 路面为实际地图，不插值两段不同裁切多边形；用区间终点的真实路面转入中间车身系。
    global_polygon = _rotate(polygon, pose1[:, None, 2])+pose1[:, None, :2]
    local_polygon = _rotate(global_polygon[:, None]-pose[..., None, :2], -yaw[..., None])
    scores = frame_scores(objects.flatten(0, 1), mask[:, None].expand(-1, steps, -1).flatten(0, 1),
                          local_polygon.flatten(0, 1), count[:, None].expand(-1, steps).flatten(),
                          scalars.flatten(0, 1), footprint, config)
    average = lambda key: (scores[key].view(n, steps)*used).sum(-1)/needed
    result = {key: average(key) for key in ("speed", "acceleration", "lane_deviation", "near_worst", "offroad")}
    result["overlap_worst"] = scores["overlap_worst"].view(n, steps).masked_fill(~used, 0).amax(-1)
    result["offroad_any"] = scores["offroad"].view(n, steps).masked_fill(~used, 0).amax(-1)
    result["context_valid"] = torch.tensor([bool(x.get("obstacles_valid", False) and y.get("obstacles_valid", False)
                              and len(x["road_polygon_local"]) >= 3 and len(y["road_polygon_local"]) >= 3)
                          for x, y in zip(first, last)], device=device)
    for reason in ("ambiguous", "type", "jump", "unresolved", "interpolated", "far_change"):
        result[reason] = torch.tensor([reason in pair[2] for pair in pairs], device=device)
    result["id_valid"] = ~(result["ambiguous"] | result["type"] | result["unresolved"])
    result["time_valid"] = torch.tensor([0 < y["timestamp_ns"]-x["timestamp_ns"] <= 1.5*dt*1e9
                                         for x, y in zip(first, last)], device=device)
    result["motion_valid"] = within_limit & ~result["jump"]
    result["valid"] = result["context_valid"] & result["id_valid"] & result["time_valid"] & result["motion_valid"]
    result["substeps"] = needed
    return result


@torch.no_grad()
def score_episode(records, config, footprint, horizon, decision_hz, device="auto", batch_size=32):
    """一次计算整个episode的原单帧分项和新增8秒质量，返回CPU结果供原构建循环取用。

    8秒窗口仅做评分；不会把next_observation从0.1秒后改成8秒后，也不改gamma。
    不可确认的区间禁用窗口的RL更新，保存逐区间原因。
    """
    if (horizon < 1 or batch_size < 1 or not np.isfinite(decision_hz) or decision_hz <= 0
            or not 1 <= config.trajectory_min_substeps <= config.trajectory_max_substeps
            or not np.isfinite(config.trajectory_max_motion_m) or config.trajectory_max_motion_m <= 0
            or not np.isfinite(config.trajectory_quality_weight) or config.trajectory_quality_weight < 0
            or not np.isfinite(config.trajectory_offroad_any_weight) or config.trajectory_offroad_any_weight < 0):
        raise ValueError("Invalid trajectory reward horizon/batch/weights/interpolation settings")
    device = resolve_reward_device(device)
    frames = [record["aux"] for record in records]
    if len(frames) <= horizon:
        return None
    frames, match_stats = prepare_frames(frames)
    raw, intervals = {}, {}
    for start in range(0, len(frames), batch_size):
        packed = _pack_frames(frames[start:start+batch_size], device)
        scored = frame_scores(*packed, footprint, config)
        for key, value in scored.items(): raw.setdefault(key, []).append(value)
    raw = {key: torch.cat(value) for key, value in raw.items()}
    for start in range(0, len(frames)-1, batch_size):
        scored = _interval_scores(frames[start:start+batch_size+1], config, footprint, device, 1/decision_hz)
        for key, value in scored.items(): intervals.setdefault(key, []).append(value)
    intervals = {key: torch.cat(value) for key, value in intervals.items()}
    count = len(frames)-horizon
    terms = {"speed": raw["speed"][1:count+1], "acceleration": raw["acceleration"][1:count+1],
             "lane_deviation": raw["lane_deviation"][1:count+1],
             "offroad": -config.offroad*raw["offroad"][1:count+1],
             "obstacle": -config.obstacle*raw["near_mean"][:count],
             "collision": -config.obstacle*config.collision*raw["overlap_mean"][:count],
             "completion": raw["speed"].new_zeros(count)}
    window = lambda key: intervals[key].unfold(0, horizon, 1)
    weight = config.trajectory_quality_weight
    for key in ("speed", "acceleration", "lane_deviation"):
        terms["trajectory_"+key] = weight*window(key).mean(-1)
    terms["trajectory_obstacle"] = -weight*config.obstacle*window("near_worst").mean(-1)
    terms["trajectory_collision"] = -weight*config.obstacle*config.collision*window("overlap_worst").amax(-1)
    terms["trajectory_offroad"] = -weight*config.offroad*window("offroad").mean(-1)
    terms["trajectory_offroad_any"] = -weight*config.trajectory_offroad_any_weight*window("offroad_any").amax(-1)
    coverage = window("valid").to(torch.float64).mean(-1)
    times = torch.tensor([f["timestamp_ns"] for f in frames], dtype=torch.int64, device=device)
    time_ok = ((times[horizon:]-times[:-horizon])-horizon/decision_hz*1e9).abs() <= .5/decision_hz*1e9
    valid = window("valid").all(-1) & time_ok
    reasons = {key.replace("_valid", ""): int((~window(key).all(-1)).sum().item())
               for key in ("context_valid", "id_valid", "time_valid", "motion_valid")}
    reasons["horizon_time"] = int((~time_ok).sum().item())
    # bit 0..6 分别为上下文、时间、插值超限、歧义、类型冲突、跳变、近处未知。
    bits = sum((1 << i)*bad.long() for i,bad in enumerate((
        ~intervals["context_valid"], ~intervals["time_valid"], ~intervals["motion_valid"] & ~intervals["jump"],
        intervals["ambiguous"], intervals["type"], intervals["jump"], intervals["unresolved"])))
    for key in ("interpolated","far_change","jump","ambiguous","type","unresolved"):
        match_stats[key+"_intervals"] = int(intervals[key].sum())
    return dict(interval_flags=bits.unfold(0,horizon,1).byte().cpu().numpy(),
                time_ok=time_ok.cpu().numpy(), match_stats=dict(match_stats),
                terms=torch.stack([terms[key] for key in TERM_NAMES], -1).cpu().numpy(),
                valid=valid.cpu().numpy(), coverage=coverage.cpu().numpy(), names=TERM_NAMES,
                device=str(device), max_substeps=int(intervals["substeps"].max().item()), invalid_reasons=reasons)


@torch.no_grad()
def score_transition(current, following, completed, config, footprint, device="auto"):
    """原单帧API的GPU实现；环境短步诊断没有真实未来记录时不伪造8秒评分。"""
    device = resolve_reward_device(device)
    float(following["acceleration"])  # 保留原入口对缺失加速度的明确错误顺序。
    end = dict(following, obstacles_local=current["obstacles_local"])
    end.setdefault("lane_deviation", current.get("lane_deviation", 0))
    start = dict(end, **current)
    result = frame_scores(*_pack_frames([start, end], device), footprint, config)
    values = dict(speed=result["speed"][1], acceleration=result["acceleration"][1],
                  lane_deviation=result["lane_deviation"][1], offroad=-config.offroad*result["offroad"][1],
                  obstacle=-config.obstacle*result["near_mean"][0],
                  collision=-config.obstacle*config.collision*result["overlap_mean"][0],
                  completion=result["speed"].new_tensor(config.completion*bool(completed)))
    terms = {key: float(value) for key, value in zip(values, torch.stack(list(values.values())).cpu().numpy())}
    return sum(terms.values()), terms, bool(result["overlap_mean"][0].item() > 0), bool(result["offroad"][1].item())
