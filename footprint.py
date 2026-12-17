# V9安全损失的几何工具：把自车摆成三个覆盖圆，再计算碰撞和道路边界净空。
# 不需要单独运行。所有几何使用输入张量所在设备，支持整批GPU与梯度。
# 圆半径只有几何含义；0.5米安全距离仅在碰撞公式、道路覆盖检查中单独使用。
import math
import torch


def vehicle_circles(plan_xyv, config):
    """返回[B,T,3,2]圆心与几何半径；低速继承上个有效车头方向。"""
    xy = plan_xyv[..., :2]
    delta = xy - torch.cat((torch.zeros_like(xy[:, :1]), xy[:, :-1]), dim=1)
    length = torch.linalg.vector_norm(delta, dim=-1)
    direction = delta / length.clamp(min=1e-6)[..., None]
    direction = direction * torch.where(plan_xyv[..., 2:3] < 0, -1.0, 1.0)
    valid = length >= 0.02
    steps = torch.arange(1, xy.shape[1] + 1, device=xy.device)[None].expand_as(length)
    last = torch.where(valid, steps, torch.zeros_like(steps)).cummax(dim=1).values
    initial = torch.zeros_like(xy[:, :1])
    initial[..., 0] = 1
    choices = torch.cat((initial, direction), dim=1)
    direction = choices.gather(1, last[..., None].expand(-1, -1, 2))
    part = (config.front_to_reference_m + config.rear_to_reference_m) / 3
    offsets = (torch.arange(3, device=xy.device, dtype=xy.dtype) + 0.5) * part - config.rear_to_reference_m
    radius = math.hypot(config.width_m / 2, part / 2)
    centers = xy[:, :, None, :] + direction[:, :, None, :] * offsets[None, None, :, None]
    return centers, radius


def collision_penalty(distance, radius_sum, margin, static=False):
    """静态：安全距离不足量² + 1000×几何重叠深度²；动态保持原公式。

    不在接触处切换整项倍率，损失及其对距离的一阶导数连续。
    """
    result = torch.relu(radius_sum + margin - distance).square()
    if static:
        result = result + 1000.0 * torch.relu(radius_sum - distance).square()
    return result


def circle_obb_clearance(centers, radius, obstacle_xy, heading, size):
    """车身圆到静态有向矩形的净距离，返回[B,T,C,N]，不含安全余量。

    centers为[B,T,C,2]自车圆心；障碍物中心、朝向(cos,sin)、尺寸(长,宽)
    均为[B,N,2]，全部使用同一个自车局部坐标系。长沿障碍物朝向，宽沿侧向。
    先把圆心旋转到障碍物坐标系，计算点到矩形的有符号距离，再减圆半径。
    正数表示分离，0表示接触，负数表示重叠。矩形内部也保留穿入深度，
    不能把内部距离截成0，否则严重碰撞时会丢失向外移动的训练信号。
    使用广播整批计算，支持GPU和反向传播；边角/对称位置采用张量算子的次梯度。
    """
    relative = centers[..., None, :] - obstacle_xy[:, None, None, :, :]
    c = heading[:, None, None, :, 0]
    s = heading[:, None, None, :, 1]
    local = torch.stack((relative[..., 0] * c + relative[..., 1] * s,
                         -relative[..., 0] * s + relative[..., 1] * c), dim=-1)
    q = local.abs() - size.clamp(min=0)[:, None, None, :, :] / 2
    point_signed_distance = (torch.linalg.vector_norm(torch.relu(q), dim=-1)
                             + q.amax(dim=-1).clamp(max=0))
    return point_signed_distance - radius


def _compact_line(line, mask):
    valid = mask > 0.5
    order = torch.argsort((~valid).to(torch.int32), dim=1, stable=True)
    return line.gather(1, order[..., None].expand(-1, -1, 2)), valid.sum(dim=1)


def _line_distances(points, line, count):
    """到线段（不是离散顶点）的距离、最近投影s及总长。"""
    delta = line[:, 1:] - line[:, :-1]
    length = torch.linalg.vector_norm(delta, dim=-1)
    segment = torch.arange(length.shape[1], device=line.device)[None]
    valid = (segment < (count - 1)[:, None]) & (length > 1e-6)
    unit = delta / length.clamp(min=1e-6)[..., None]
    rel = points[:, :, None] - line[:, None, :-1]
    along = (rel * unit[:, None]).sum(dim=-1).clamp(min=0)
    along = torch.minimum(along, length[:, None])
    projection = line[:, None, :-1] + along[..., None] * unit[:, None]
    distance = torch.linalg.vector_norm(points[:, :, None] - projection, dim=-1)
    distance = distance.masked_fill(~valid[:, None], 1e6)
    nearest = distance.argmin(dim=-1)
    cumulative = (length * valid).cumsum(dim=1)
    start_s = cumulative - length * valid
    s = (start_s[:, None] + along).gather(2, nearest[..., None]).squeeze(-1)
    return distance.gather(2, nearest[..., None]).squeeze(-1), s, cumulative[:, -1], valid.any(dim=1)


def _inside_compact_polygon(points, polygon, count):
    index = torch.arange(polygon.shape[1], device=polygon.device)[None].expand(polygon.shape[0], -1)
    following = torch.where(index + 1 < count[:, None], index + 1, torch.zeros_like(index))
    other = polygon.gather(1, following[..., None].expand(-1, -1, 2))
    x, y = points[..., 0:1], points[..., 1:2]
    xi, yi = polygon[:, None, :, 0], polygon[:, None, :, 1]
    xj, yj = other[:, None, :, 0], other[:, None, :, 1]
    denom = yj - yi
    denom = torch.where(denom.abs() > 1e-8, denom, torch.ones_like(denom))
    crosses = ((yi > y) != (yj > y)) & (index < count[:, None])[:, None]
    return (crosses & (x < (xj - xi) * (y - yi) / denom + xi)).sum(dim=-1).remainder(2).bool()


def body_offroad_loss(centers, radius, left, left_mask, right, right_mask, margin):
    """左右边界围成道路；端部仅用于内外判断，不作为被惩罚的物理边界。

    两条边界均须在圆心前后覆盖radius+margin。覆盖不足单独统计，不能当成安全证据。
    越界惩罚仅使用几何半径，不加margin（按用户修改后的v9计划）。
    """
    flat = centers.flatten(1, 2)
    left, nl = _compact_line(left, left_mask)
    right, nr = _compact_line(right, right_mask)
    ld, ls, ll, lv = _line_distances(flat, left, nl)
    rd, rs, rl, rv = _line_distances(flat, right, nr)
    coverage = radius + margin
    covered = (lv[:, None] & rv[:, None] & (ls >= coverage) & (rs >= coverage)
               & (ls <= ll[:, None] - coverage) & (rs <= rl[:, None] - coverage))
    # 反转右边界后再紧凑排列，正确连接最后一个有效点而不是补零点。
    polygon = torch.cat((left, right.flip(1)), dim=1)
    indices = torch.arange(left.shape[1], device=left.device)[None]
    pmask = torch.cat((indices < nl[:, None], (indices < nr[:, None]).flip(1)), dim=1)
    polygon, count = _compact_line(polygon, pmask)
    inside = _inside_compact_polygon(flat, polygon, count)
    distance = torch.minimum(ld, rd)
    signed = torch.where(inside, distance, -distance)
    penalty = torch.relu(radius - signed).square()
    penalty = torch.where(covered, penalty, torch.zeros_like(penalty)).reshape(centers.shape[:-1])
    covered = covered.reshape(centers.shape[:-1])
    time_valid = covered.any(dim=-1)
    loss = (penalty.amax(dim=-1) * time_valid).sum() / time_valid.sum().clamp(min=1)
    return loss, (~covered).to(centers.dtype).mean()
