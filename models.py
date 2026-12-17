# 【这个文件是做什么的】
# 这里定义v9网络：障碍物按位置姿态/形状/运动分组编码，未来轨迹由128维GRU解码。
#
# 【v8 最重要的变化】
# 1. 自车规划不再输出 [relative_x, relative_y, v]，而是输出中心线曲线坐标 [s, l, v]。
# 2. 自车规划时长从 10 秒变为 8 秒：10Hz × 8s = 80 个点，共 240 个数字。
# 3. 动态障碍物预测从 5 秒变为 3 秒：10Hz × 3s = 30 个点。
# 4. 每条道路线先用 1D-CNN 编码成 line token。
# 5. 当前道路/左邻道/右邻道都按 左边界-中心线-右边界 组成 road token。
# 6. freespace_polygon 单独用 1D-CNN 编码成 freespace token。
# 7. 道路状态字段通过 condition MLP 加到对应 road token 上。
# 8. 所有道路 token 完成编码后，先做道路级 self-attention，再压成 road_context_token。
# 9. 障碍物类型改用 embedding，不再把 type_norm/is_unknown_type 当连续特征。
# 10. 静态障碍物逐个编码后直接 attention pooling 成静态摘要 token。
# 11. 动态障碍物逐个用三层 NeighborhoodAttention + 1D-CNN 编码，
#     再做动态障碍物之间 self-attention 和 attention pooling。
# 12. Observation token 再做 self attention：ego、道路、障碍物先互相交流。
# 13. 自车规划使用 cross attention：未来每个规划点会主动看道路、静态障碍物、
#    以及动态障碍物预测分支的中间特征。
#
# 【动态障碍物预测怎么看】
# 动态障碍物预测分支使用 self attention 后的 dynamic obstacle token。
# 也就是说，它允许看 ego、道路、边界、邻道和其他障碍物上下文。
# 这样车辆、小电驴等会沿道路运动的目标，在弯道上不容易只做直线外推。
#
# 【为什么 plan 不直接吃障碍物预测输出】
# 动态障碍物预测输出是网络“猜”的未来轨迹，不是真实采集的 observation。
# 如果把这个猜测结果再喂给 plan，猜错时会把规划也带歪。
# 所以现在改成：
# dynamic obstacle token -> obstacle_motion_encoder -> obstacle_motion_tokens
# obstacle_motion_tokens 是中间理解特征，不是最终轨迹结果。
# plan 可以看这些中间特征；obstacle_head 再单独用这些特征输出障碍物未来轨迹。

import torch
from torch import nn

from .feature_layout import (
    DYNAMIC_OBSTACLE_ACTION_DIM,
    DYNAMIC_OBSTACLE_COUNT,
    DYNAMIC_OBSTACLE_FEATURE_COUNT,
    DYNAMIC_OBSTACLE_FEATURES,
    DYNAMIC_OBSTACLE_FUTURE_STEPS,
    DYNAMIC_OBSTACLE_HISTORY_SLICE,
    DYNAMIC_OBSTACLE_HISTORY_STEPS,
    EGO_ACTION_DIM,
    EGO_DIM,
    EGO_MOTION_FEATURES,
    EGO_POSE_FEATURES,
    EGO_WAYPOINTS,
    OBSTACLE_SLICE,
    OBSTACLE_TYPE_EMBEDDING_COUNT,
    OBSERVATION_DIM,
    CURRENT_ROAD_CONDITION_FEATURES,
    CURRENT_ROAD_CONDITION_SLICE,
    FREESPACE_CONDITION_FEATURES,
    FREESPACE_CONDITION_SLICE,
    LEFT_ROAD_CONDITION_FEATURES,
    LEFT_ROAD_CONDITION_SLICE,
    RIGHT_ROAD_CONDITION_FEATURES,
    RIGHT_ROAD_CONDITION_SLICE,
    ROAD_META_SLICE,
    ROAD_POINTS_PER_POLYLINE,
    ROAD_POINT_FEATURE_COUNT,
    ROAD_POLYLINE_COUNT,
    ROAD_POLYLINE_NAMES,
    ROAD_POLYLINE_SLICE,
    STATIC_OBSTACLE_COUNT,
    STATIC_OBSTACLE_FEATURE_COUNT,
    STATIC_OBSTACLE_FEATURES,
    STATIC_OBSTACLE_TYPE_SLICE,
    TASK_SLICE,
    DYNAMIC_OBSTACLE_TYPE_SLICE,
)


CENTERLINE_INDEX = ROAD_POLYLINE_NAMES.index("centerline_points")
FREESPACE_INDEX = ROAD_POLYLINE_NAMES.index("freespace_polygon")
CURRENT_ROAD_INDICES = (
    ROAD_POLYLINE_NAMES.index("left_boundary_points"),
    ROAD_POLYLINE_NAMES.index("centerline_points"),
    ROAD_POLYLINE_NAMES.index("right_boundary_points"),
)
LEFT_ROAD_INDICES = (
    ROAD_POLYLINE_NAMES.index("left_lane_left_boundary_points"),
    ROAD_POLYLINE_NAMES.index("left_lane_centerline_points"),
    ROAD_POLYLINE_NAMES.index("left_lane_right_boundary_points"),
)
RIGHT_ROAD_INDICES = (
    ROAD_POLYLINE_NAMES.index("right_lane_left_boundary_points"),
    ROAD_POLYLINE_NAMES.index("right_lane_centerline_points"),
    ROAD_POLYLINE_NAMES.index("right_lane_right_boundary_points"),
)
STRUCTURED_ROAD_INDEX_GROUPS = (
    CURRENT_ROAD_INDICES,
    LEFT_ROAD_INDICES,
    RIGHT_ROAD_INDICES,
)
ROAD_TOKEN_COUNT = 4
FREESPACE_ROAD_TOKEN = 0
CURRENT_ROAD_TOKEN = 1
LEFT_ROAD_TOKEN = 2
RIGHT_ROAD_TOKEN = 3


def _check_observation_dim(observation_dim):
    if observation_dim != OBSERVATION_DIM:
        raise ValueError(
            "This v9 model expects observation_dim=%d, got %d. "
            "Rebuild the NPZ with the current vehicle-build-dataset."
            % (OBSERVATION_DIM, observation_dim))


def _masked_mean(values, mask, dim):
    return (values * mask).sum(dim=dim) / mask.sum(dim=dim).clamp(min=1.0)


class RoadLineCNNEncoder(nn.Module):
    """Encode one or more ordered road polylines into one token per line.

    小学生版：
    一条道路线有 32 个点。1D-CNN 像一把小尺子沿着这 32 个点滑过去，
    看这条线是直的、弯的、还是突然拐弯。最后把整条线压缩成 1 个 token。
    """

    def __init__(self, hidden_dim):
        super().__init__()
        quarter = max(16, hidden_dim // 4)
        half = max(32, hidden_dim // 2)
        self.network = nn.Sequential(
            nn.Conv1d(ROAD_POINT_FEATURE_COUNT, quarter, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv1d(quarter, half, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv1d(half, hidden_dim, kernel_size=3, padding=1), nn.ReLU(),
        )

    def forward(self, lines):
        batch, line_count, point_count, _ = lines.shape
        mask = lines[..., -1:].clamp(0.0, 1.0)
        flat = (lines * mask).reshape(batch * line_count, point_count, ROAD_POINT_FEATURE_COUNT)
        encoded = self.network(flat.transpose(1, 2)).transpose(1, 2)
        point_mask = mask.reshape(batch * line_count, point_count, 1)
        encoded = encoded * point_mask
        pooled = encoded.sum(dim=1) / point_mask.sum(dim=1).clamp(min=1.0)
        valid = point_mask.amax(dim=1).squeeze(-1)
        tokens = pooled.reshape(batch, line_count, -1) * valid.reshape(batch, line_count, 1)
        return tokens, valid.reshape(batch, line_count)


class AttentionPooling(nn.Module):
    """Compress a small token set into one token using a learned query."""

    def __init__(self, hidden_dim, attention_heads=4):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, hidden_dim) * 0.02)
        self.attention = nn.MultiheadAttention(hidden_dim, attention_heads, batch_first=True)

    def forward(self, tokens, valid_mask):
        batch = tokens.shape[0]
        valid_mask = valid_mask.bool()
        safe_mask = valid_mask.clone()
        empty = ~safe_mask.any(dim=1)
        if empty.any():
            safe_mask[empty, 0] = True
        query = self.query.unsqueeze(0).expand(batch, -1, -1)
        pooled, _ = self.attention(query, tokens, tokens, key_padding_mask=~safe_mask)
        pooled = pooled.squeeze(1)
        return pooled * valid_mask.any(dim=1, keepdim=True).to(tokens.dtype)


class TokenSelfAttentionBlock(nn.Module):
    """Small self-attention block for road line tokens or road-level tokens."""

    def __init__(self, hidden_dim, attention_heads=4, dropout=0.1):
        super().__init__()
        self.norm_attention = nn.LayerNorm(hidden_dim)
        self.attention = nn.MultiheadAttention(
            hidden_dim, attention_heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.norm_ffn = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

    def forward(self, tokens, valid_mask):
        valid_mask = valid_mask.bool()
        safe_mask = valid_mask.clone()
        empty = ~safe_mask.any(dim=1)
        if empty.any():
            safe_mask[empty, 0] = True
        tokens = tokens * valid_mask[..., None].to(tokens.dtype)
        normalized = self.norm_attention(tokens)
        attended, _ = self.attention(
            normalized, normalized, normalized,
            key_padding_mask=~safe_mask,
            need_weights=False,
        )
        tokens = tokens + self.dropout(attended)
        tokens = tokens * valid_mask[..., None].to(tokens.dtype)
        refined = self.ffn(self.norm_ffn(tokens))
        tokens = tokens + self.dropout(refined)
        return tokens * valid_mask[..., None].to(tokens.dtype)


class SingleRoadEncoder(nn.Module):
    """Encode left-boundary/centerline/right-boundary into one road token."""

    def __init__(self, hidden_dim, attention_heads=4, dropout=0.1):
        super().__init__()
        self.line_encoder = RoadLineCNNEncoder(hidden_dim)
        self.line_type_embedding = nn.Embedding(3, hidden_dim)
        self.line_attention = TokenSelfAttentionBlock(hidden_dim, attention_heads, dropout)
        self.pool = AttentionPooling(hidden_dim, attention_heads)

    def forward(self, road_lines):
        tokens, mask = self.line_encoder(road_lines)
        line_types = torch.arange(3, device=road_lines.device)
        tokens = tokens + self.line_type_embedding(line_types).unsqueeze(0)
        tokens = self.line_attention(tokens, mask)
        return self.pool(tokens, mask), mask.any(dim=1)


class MultiRoadEncoder(nn.Module):
    """Encode freespace, current lane and neighbor lanes into one road context token."""

    def __init__(self, hidden_dim, attention_heads=4, dropout=0.1):
        super().__init__()
        self.freespace_encoder = RoadLineCNNEncoder(hidden_dim)
        self.structured_road_encoder = SingleRoadEncoder(hidden_dim, attention_heads, dropout)
        self.freespace_condition = nn.Sequential(
            nn.Linear(len(FREESPACE_CONDITION_FEATURES), hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.current_condition = nn.Sequential(
            nn.Linear(len(CURRENT_ROAD_CONDITION_FEATURES), hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.left_condition = nn.Sequential(
            nn.Linear(len(LEFT_ROAD_CONDITION_FEATURES), hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.right_condition = nn.Sequential(
            nn.Linear(len(RIGHT_ROAD_CONDITION_FEATURES), hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.road_type_embedding = nn.Embedding(ROAD_TOKEN_COUNT, hidden_dim)
        self.road_attention = TokenSelfAttentionBlock(hidden_dim, attention_heads, dropout)
        self.pool = AttentionPooling(hidden_dim, attention_heads)

    def forward(self, road, observation):
        freespace_lines = road[:, [FREESPACE_INDEX]]
        freespace_token, freespace_line_mask = self.freespace_encoder(freespace_lines)
        freespace_token = freespace_token.squeeze(1) + self.freespace_condition(
            observation[:, FREESPACE_CONDITION_SLICE])
        freespace_valid = freespace_line_mask.squeeze(1)

        road_tokens = []
        road_masks = []
        for indices, condition_slice, condition_network in (
                (CURRENT_ROAD_INDICES, CURRENT_ROAD_CONDITION_SLICE, self.current_condition),
                (LEFT_ROAD_INDICES, LEFT_ROAD_CONDITION_SLICE, self.left_condition),
                (RIGHT_ROAD_INDICES, RIGHT_ROAD_CONDITION_SLICE, self.right_condition)):
            token, valid = self.structured_road_encoder(road[:, list(indices)])
            token = token + condition_network(observation[:, condition_slice])
            road_tokens.append(token)
            road_masks.append(valid)

        tokens = torch.stack([freespace_token] + road_tokens, dim=1)
        mask = torch.stack([freespace_valid] + road_masks, dim=1)
        road_types = torch.arange(ROAD_TOKEN_COUNT, device=road.device)
        tokens = tokens + self.road_type_embedding(road_types).unsqueeze(0)
        tokens = self.road_attention(tokens, mask)
        return self.pool(tokens, mask), mask.any(dim=1)


class NeighborhoodAttentionBlock(nn.Module):
    """Local self-attention over one dynamic obstacle's 20-frame history.

    小学生版：
    每一帧只看自己附近几帧，不会把不同障碍物混在一起看。
    计算时会把 batch 和 obstacle_count 合并起来，让 GPU 一次并行算很多条历史。
    """

    def __init__(self, hidden_dim, neighborhood_size, attention_heads, dropout=0.1):
        super().__init__()
        if neighborhood_size % 2 != 1:
            raise ValueError("neighborhood_size must be odd")
        self.neighborhood_size = int(neighborhood_size)
        self.norm_attention = nn.LayerNorm(hidden_dim)
        self.attention = nn.MultiheadAttention(
            hidden_dim, attention_heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.norm_ffn = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

    def _local_attention_mask(self, steps, device):
        index = torch.arange(steps, device=device)
        distance = (index[:, None] - index[None, :]).abs()
        return distance > (self.neighborhood_size // 2)

    def forward(self, tokens, valid_mask):
        batch, obstacle_count, steps, hidden = tokens.shape
        flat_tokens = tokens.reshape(batch * obstacle_count, steps, hidden)
        flat_mask = valid_mask.reshape(batch * obstacle_count, steps).bool()
        flat_tokens = flat_tokens * flat_mask[..., None].to(flat_tokens.dtype)
        normalized = self.norm_attention(flat_tokens)
        attended, _ = self.attention(
            normalized, normalized, normalized,
            attn_mask=self._local_attention_mask(steps, tokens.device),
            need_weights=False,
        )
        flat_tokens = flat_tokens + self.dropout(attended)
        flat_tokens = flat_tokens * flat_mask[..., None].to(flat_tokens.dtype)
        refined = self.ffn(self.norm_ffn(flat_tokens))
        flat_tokens = flat_tokens + self.dropout(refined)
        flat_tokens = flat_tokens * flat_mask[..., None].to(flat_tokens.dtype)
        return flat_tokens.reshape(batch, obstacle_count, steps, hidden)


class GroupedObstacleProjection(nn.Module):
    """v9：每个物体独立分组，位置姿态/形状/运动分别映射后相加。

    每组只有一层Linear+ReLU，再共享一层融合；不是为每组复制整个大MLP。
    掩码不作为连续特征，融合后重新屏蔽无效帧。类型embedding由外部保持原流程。
    """
    def __init__(self, feature_names, hidden_dim, dynamic=False):
        super().__init__()
        groups = {
            "pose": ("relative_x", "relative_y", "heading_cos", "heading_sin", "frenet_s", "frenet_l"),
            "shape": ("length", "width"),
        }
        if dynamic:
            groups["motion"] = ("relative_vx", "relative_vy")
        self.indices = {name: tuple(feature_names.index(f) for f in fields)
                        for name, fields in groups.items()}
        self.branches = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(len(fields), hidden_dim), nn.ReLU())
            for name, fields in groups.items()})
        self.fusion = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU())

    def forward(self, values):
        mask = values[..., -1:].clamp(0, 1)
        values = values * mask
        groups = [branch(values[..., self.indices[name]]) for name, branch in self.branches.items()]
        return self.fusion(torch.stack(groups, dim=0).sum(dim=0)) * mask


class ObstacleGRUHead(nn.Module):
    """v9未来3秒解码：运动token初始化128维状态，时间特征驱动30步GRU。

    每步输出归一化局部绝对x/y，不回灌坐标、不用teacher forcing、不加Tanh。
    16维固定时间特征是8个整数频率sin/cos，不是位置傅里叶编码。
    hidden_dim=256时本头共89,218个参数；所有障碍物共享同一组权重。
    """
    def __init__(self, hidden_dim):
        super().__init__()
        self.initial = nn.Linear(hidden_dim, 128)
        self.gru = nn.GRU(16, 128, num_layers=1, batch_first=True)
        self.output = nn.Linear(128, 2)
        time = torch.arange(1, DYNAMIC_OBSTACLE_FUTURE_STEPS + 1, dtype=torch.float32)
        phase = 2 * torch.pi * (time / DYNAMIC_OBSTACLE_FUTURE_STEPS)[:, None] * torch.arange(1, 9)[None]
        self.register_buffer("time_features", torch.cat((phase.sin(), phase.cos()), dim=-1))

    def forward(self, tokens):
        flat = tokens.reshape(-1, tokens.shape[-1])
        initial = self.initial(flat).unsqueeze(0)
        times = self.time_features.to(dtype=tokens.dtype).unsqueeze(0).expand(flat.shape[0], -1, -1)
        sequence, _ = self.gru(times, initial)
        return self.output(sequence).reshape(*tokens.shape[:-1], DYNAMIC_OBSTACLE_FUTURE_STEPS * 2)


class StaticObstacleEncoder(nn.Module):
    """Encode each static obstacle independently, then attention-pool a static summary.

    小学生版：
    先一个一个看静态障碍物，再用注意力挑出重要障碍物总结成 static_context。
    不把 10 个障碍物揉成一个大向量。
    """

    def __init__(self, hidden_dim, attention_heads=4):
        super().__init__()
        self.geometry_network = GroupedObstacleProjection(STATIC_OBSTACLE_FEATURES, hidden_dim)
        self.type_embedding = nn.Embedding(OBSTACLE_TYPE_EMBEDDING_COUNT, hidden_dim)
        self.pool = AttentionPooling(hidden_dim, attention_heads)

    def forward(self, obstacles, obstacle_types):
        mask = obstacles[..., -1:].clamp(0.0, 1.0)
        type_index = obstacle_types.long().clamp(0, OBSTACLE_TYPE_EMBEDDING_COUNT - 1)
        encoded = self.geometry_network(obstacles * mask)
        encoded = encoded + self.type_embedding(type_index)
        encoded = encoded * mask
        object_mask = mask.squeeze(-1)
        context = self.pool(encoded, object_mask)
        return encoded, object_mask, context


class DynamicObstacleHistoryEncoder(nn.Module):
    """Encode each dynamic obstacle independently, then fuse dynamic obstacle tokens.

    小学生版：
    每个动态障碍物先看自己的 20 帧历史。
    三层 NeighborhoodAttention 分别近看、中看、远看。
    然后 1D-CNN 把这个障碍物的历史压成 1 个 token。
    最后直接聚合成 dynamic_context，不再让动态障碍物之间额外 self-attention。
    因为 TrajectoryActor 后面已经会让 dynamic_tokens 和 ego/road/static_context 一起做全局 self-attention。
    """

    def __init__(self, hidden_dim, dropout=0.1):
        super().__init__()
        if hidden_dim % 8 != 0:
            raise ValueError("hidden_dim must be divisible by 8 for dynamic obstacle NeighborhoodAttention")
        self.input_projection = GroupedObstacleProjection(DYNAMIC_OBSTACLE_FEATURES, hidden_dim, dynamic=True)
        self.neighborhood_layers = nn.ModuleList([
            NeighborhoodAttentionBlock(hidden_dim, neighborhood_size=3, attention_heads=2, dropout=dropout),
            NeighborhoodAttentionBlock(hidden_dim, neighborhood_size=5, attention_heads=4, dropout=dropout),
            NeighborhoodAttentionBlock(hidden_dim, neighborhood_size=9, attention_heads=8, dropout=dropout),
        ])
        self.history_fusion = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.type_embedding = nn.Embedding(OBSTACLE_TYPE_EMBEDDING_COUNT, hidden_dim)
        self.temporal_cnn = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1), nn.ReLU(),
        )
        self.pool = AttentionPooling(hidden_dim, attention_heads=4)

    def forward(self, history, obstacle_types):
        mask = history[..., -1:].clamp(0.0, 1.0)
        object_mask = mask.amax(dim=2).squeeze(-1)
        encoded = self.input_projection(history * mask) * mask
        layer_outputs = []
        current = encoded
        frame_mask = mask.squeeze(-1)
        for layer in self.neighborhood_layers:
            current = layer(current, frame_mask)
            layer_outputs.append(current)
        fused = self.history_fusion(torch.cat(layer_outputs, dim=-1))
        type_index = obstacle_types.long().clamp(0, OBSTACLE_TYPE_EMBEDDING_COUNT - 1)
        fused = (fused + self.type_embedding(type_index)) * mask

        batch, obstacle_count, steps, hidden = fused.shape
        flat = fused.reshape(batch * obstacle_count, steps, hidden).transpose(1, 2)
        encoded_steps = self.temporal_cnn(flat).transpose(1, 2)
        flat_mask = mask.reshape(batch * obstacle_count, steps, 1)
        encoded_steps = encoded_steps * flat_mask
        pooled = encoded_steps.sum(dim=1) / flat_mask.sum(dim=1).clamp(min=1.0)
        tokens = pooled.reshape(batch, obstacle_count, hidden) * object_mask[..., None]
        context = self.pool(tokens, object_mask)
        return tokens, object_mask, context


class ObservationSelfAttentionBlock(nn.Module):
    """Let ego, road and obstacle tokens exchange information before task heads.

    小学生版：
    原来 ego、lane、obs 像一堆同学各说各的。
    这个 block 让它们先开一次小会：
    - ego 可以看哪个障碍物在前方；
    - 障碍物可以看自己在哪条道路上；
    - 道路边界可以告诉规划哪里不能走。
    """

    def __init__(self, hidden_dim, attention_heads=4, dropout=0.1):
        super().__init__()
        self.norm_attention = nn.LayerNorm(hidden_dim)
        self.attention = nn.MultiheadAttention(
            hidden_dim, attention_heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.norm_ffn = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

    def forward(self, tokens, valid_mask):
        valid_mask = valid_mask.bool()
        safe_mask = valid_mask.clone()
        empty = ~safe_mask.any(dim=1)
        if empty.any():
            safe_mask[empty, 0] = True
        tokens = tokens * valid_mask[..., None].to(tokens.dtype)
        normalized = self.norm_attention(tokens)
        attended, _ = self.attention(
            normalized, normalized, normalized,
            key_padding_mask=~safe_mask,
            need_weights=False,
        )
        tokens = tokens + self.dropout(attended)
        tokens = tokens * valid_mask[..., None].to(tokens.dtype)
        refined = self.ffn(self.norm_ffn(tokens))
        tokens = tokens + self.dropout(refined)
        return tokens * valid_mask[..., None].to(tokens.dtype)


class PlanningDecoderLayer(nn.Module):
    """One lightweight Transformer decoder layer for future trajectory query tokens.

    小学生版：
    每个未来路径点都是一个 planning query。
    这一层先让 80 个未来路径点互相商量：
    “前后点要连起来，别前面往左、后面突然飞出去。”
    然后这些路径点再一起去看 ego、road、static_context、dynamic_tokens。

    这里不使用 causal mask。
    因为我们不是像写作文那样一个字一个字生成路径，
    而是一次性预测整条未来路径，所以未来 80 个路径点可以互相看。
    """

    def __init__(self, hidden_dim, attention_heads=4, dropout=0.1):
        super().__init__()
        self.norm_self = nn.LayerNorm(hidden_dim)
        self.self_attention = nn.MultiheadAttention(
            hidden_dim, attention_heads, dropout=dropout, batch_first=True)
        self.norm_cross = nn.LayerNorm(hidden_dim)
        self.cross_attention = nn.MultiheadAttention(
            hidden_dim, attention_heads, dropout=dropout, batch_first=True)
        self.norm_ffn = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, query_tokens, memory, memory_valid):
        self_attended, _ = self.self_attention(
            self.norm_self(query_tokens),
            self.norm_self(query_tokens),
            self.norm_self(query_tokens),
            need_weights=False,
        )
        query_tokens = query_tokens + self.dropout(self_attended)

        cross_attended, _ = self.cross_attention(
            self.norm_cross(query_tokens),
            memory,
            memory,
            key_padding_mask=~memory_valid.bool(),
            need_weights=False,
        )
        query_tokens = query_tokens + self.dropout(cross_attended)

        refined = self.ffn(self.norm_ffn(query_tokens))
        query_tokens = query_tokens + self.dropout(refined)
        return query_tokens


class ObservationEncoder(nn.Module):
    """分别编码自车、道路与障碍物。

    自车运动输入3个数(speed/acceleration/steer)；位姿输入6个数：
    x/y、cos(yaw)/sin(yaw)、当前中心线上的s/l。前4项为自车局部位姿，
    原始特征固定0/0/1/0，经过训练集归一化后常量项通常为0。s/l明确告诉网络
    当前车在规划参考线的哪个位置，不再读取采集包中的lane_deviation。
    两组特征各自经MLP后拼接投影成ego token；维度从feature_layout自动读取。
    """

    def __init__(self, observation_dim, hidden_dim=256):
        super().__init__()
        _check_observation_dim(observation_dim)
        self.motion_dim = len(EGO_MOTION_FEATURES)
        self.pose_dim = len(EGO_POSE_FEATURES)
        self.ego_motion_network = nn.Sequential(
            nn.Linear(self.motion_dim, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
        )
        self.ego_pose_network = nn.Sequential(
            nn.Linear(self.pose_dim, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
        )
        scalar_tail_dim = (TASK_SLICE.stop - TASK_SLICE.start) + (ROAD_META_SLICE.stop - ROAD_META_SLICE.start)
        self.scalar_tail_network = nn.Sequential(
            nn.Linear(scalar_tail_dim, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
        )
        self.ego_token_projection = nn.Linear(128, hidden_dim)
        self.scalar_token_projection = nn.Linear(64, hidden_dim)
        self.road_encoder = MultiRoadEncoder(hidden_dim)
        self.static_obstacle_encoder = StaticObstacleEncoder(hidden_dim, attention_heads=4)
        self.dynamic_history_encoder = DynamicObstacleHistoryEncoder(hidden_dim, dropout=0.1)
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )

    def encode_parts(self, observation):
        ego = observation[:, :EGO_DIM]
        ego_motion = self.ego_motion_network(ego[:, :self.motion_dim])
        ego_pose = self.ego_pose_network(ego[:, self.motion_dim:self.motion_dim + self.pose_dim])
        ego_token = self.ego_token_projection(torch.cat([ego_motion, ego_pose], dim=-1)).unsqueeze(1)

        scalar_tail = observation[:, TASK_SLICE.start:ROAD_META_SLICE.stop]
        scalar_token = self.scalar_token_projection(self.scalar_tail_network(scalar_tail)).unsqueeze(1)

        road = observation[:, ROAD_POLYLINE_SLICE].reshape(
            -1, ROAD_POLYLINE_COUNT, ROAD_POINTS_PER_POLYLINE, ROAD_POINT_FEATURE_COUNT)
        road_context_token, road_context_mask = self.road_encoder(road, observation)
        road_context_token = road_context_token.unsqueeze(1)
        road_context_mask = road_context_mask.unsqueeze(1)

        static_obstacles = observation[:, OBSTACLE_SLICE].reshape(
            -1, STATIC_OBSTACLE_COUNT, STATIC_OBSTACLE_FEATURE_COUNT)
        static_types = observation[:, STATIC_OBSTACLE_TYPE_SLICE].reshape(
            -1, STATIC_OBSTACLE_COUNT)
        static_tokens, static_mask, static_context_token = self.static_obstacle_encoder(
            static_obstacles, static_types)
        static_context_token = static_context_token.unsqueeze(1)
        static_context_mask = static_mask.any(dim=1, keepdim=True)

        dynamic = observation[:, DYNAMIC_OBSTACLE_HISTORY_SLICE].reshape(
            -1, DYNAMIC_OBSTACLE_COUNT, DYNAMIC_OBSTACLE_HISTORY_STEPS, DYNAMIC_OBSTACLE_FEATURE_COUNT)
        dynamic_types = observation[:, DYNAMIC_OBSTACLE_TYPE_SLICE].reshape(
            -1, DYNAMIC_OBSTACLE_COUNT, DYNAMIC_OBSTACLE_HISTORY_STEPS)
        dynamic_tokens, dynamic_mask, dynamic_context_token = self.dynamic_history_encoder(
            dynamic, dynamic_types)
        dynamic_context_token = dynamic_context_token.unsqueeze(1)
        dynamic_context_mask = dynamic_mask.any(dim=1, keepdim=True)

        return {
            "ego_token": ego_token,
            "scalar_token": scalar_token,
            "road_context_token": road_context_token,
            "road_context_mask": road_context_mask,
            "static_tokens": static_tokens,
            "static_mask": static_mask,
            "static_context_token": static_context_token,
            "static_context_mask": static_context_mask,
            "dynamic_tokens": dynamic_tokens,
            "dynamic_mask": dynamic_mask,
            "dynamic_context_token": dynamic_context_token,
            "dynamic_context_mask": dynamic_context_mask,
        }

    def forward(self, observation):
        parts = self.encode_parts(observation)
        road = _masked_mean(parts["road_context_token"], parts["road_context_mask"][..., None], dim=1)
        static = _masked_mean(parts["static_context_token"], parts["static_context_mask"][..., None], dim=1)
        dynamic = _masked_mean(parts["dynamic_context_token"], parts["dynamic_context_mask"][..., None], dim=1)
        global_token = (parts["ego_token"].squeeze(1) + parts["scalar_token"].squeeze(1)) * 0.5
        return self.fusion(torch.cat([global_token, road, static, dynamic], dim=-1))


class TrajectoryActor(nn.Module):
    """Multi-task v9 actor: grouped obstacle encoding, GRU prediction, unchanged plan decoder.

    小学生版：
    这个网络同时做两件事：
    1. plan：给自车规划未来 8 秒路径；
    2. obstacle：预测动态障碍物未来 3 秒路线。

    注意：
    plan 不直接看 obstacle 最后输出的预测路线。
    因为那条路线是模型猜出来的，猜错了会污染 plan。

    现在的做法是：
    dynamic obstacle token 先经过 obstacle_motion_encoder 变成“障碍物运动理解特征”，
    这个中间特征同时给：
    - obstacle_head：用于输出障碍物预测路线；
    - planning_decoder：用于帮助自车规划避让和跟车。

    plan 网络说明：
    旧版 plan 是 planning query 直接 cross-attention 看 observation memory，
    然后用 MLP 输出路径。

    现在改成轻量 Transformer decoder：
    1. 80 个 planning query 先加 time embedding，知道自己是第几个未来路径点；
    2. 每层 decoder 先做 query self-attention，让未来路径点之间互相商量；
    3. 再做 cross-attention，让未来路径点去看 ego/road/static_context/dynamic_tokens；
    4. 最后 FFN 细化，再输出每个路径点的 s/l/v。

    这样做的目的：
    让第 1 秒、第 2 秒、第 5 秒、第 8 秒路径点之间形成连续关系，
    减少远端路径点发散、弯道不跟着拐的问题。

    参数量说明：
    当前默认训练配置已经从 hidden_dim=512 降到 hidden_dim=256。
    按 hidden_dim=256、attention_heads=4、self_attention_layers=2、
    plan_decoder_layers=2 统计，v9 TrajectoryActor共有8,331,909个可训练参数，
    比v8增加7,558个；GRU内部递推30次，参数小幅增加不代表推理耗时不变。

    参数主要分布：
    - encoder：5,401,088 个参数，负责自车、道路、分组静态/动态障碍物编码；
    - observation_self_attention：1,054,208 个参数，负责让 ego/road/obs token 互相交流；
    - obstacle_motion_encoder：131,584 个参数，负责提取动态障碍物运动特征；
    - obstacle_head：89,218 个参数，128维GRU输出动态障碍物预测路线；
    - planning_decoder：1,581,568 个参数，负责 future query self-attention + observation cross-attention；
    - planning_head：33,283 个参数，负责输出自车规划路径。

    小学生版：
    hidden_dim 就像每个 token 的“脑袋宽度”。
    512 是大脑袋，256 是小一号的大脑袋。
    很多层的参数量接近 hidden_dim × hidden_dim，
    所以 512 降到 256 后，虽然又加入了 plan decoder，
    Actor仍然约833万参数。另有40,960个planning query/time embedding参数计入总量。
    """

    def __init__(self, observation_dim, action_dim=EGO_ACTION_DIM, hidden_dim=256,
                 obstacle_action_dim=DYNAMIC_OBSTACLE_ACTION_DIM, attention_heads=4,
                 self_attention_layers=2, dropout=0.1, plan_decoder_layers=2,
                 plan_output_activation="linear", obstacle_output_activation="linear"):
        super().__init__()
        if action_dim != EGO_ACTION_DIM:
            raise ValueError("TrajectoryActor planning action_dim must be %d, got %d" % (EGO_ACTION_DIM, action_dim))
        if obstacle_action_dim != DYNAMIC_OBSTACLE_ACTION_DIM:
            raise ValueError("TrajectoryActor obstacle_action_dim must be %d, got %d" % (
                DYNAMIC_OBSTACLE_ACTION_DIM, obstacle_action_dim))
        if hidden_dim % attention_heads != 0:
            raise ValueError("hidden_dim must be divisible by attention_heads")
        self.encoder = ObservationEncoder(observation_dim, hidden_dim)
        self.observation_self_attention = nn.ModuleList([
            ObservationSelfAttentionBlock(
                hidden_dim, attention_heads=attention_heads, dropout=dropout)
            for _ in range(int(self_attention_layers))
        ])
        self.obstacle_motion_encoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )
        # 和规划头一样：归一化尺度不是道路/障碍物位置的硬边界。
        # v9仅支持GRU+linear；旧布局/旧Tanh模型必须在加载处明确拒绝。
        if obstacle_output_activation != "linear":
            raise ValueError("Unknown obstacle_output_activation: %s" % obstacle_output_activation)
        self.obstacle_output_activation = obstacle_output_activation
        self.obstacle_head = ObstacleGRUHead(hidden_dim)
        self.planning_queries = nn.Parameter(torch.randn(EGO_WAYPOINTS, hidden_dim) * 0.02)
        self.planning_time_embedding = nn.Parameter(torch.randn(EGO_WAYPOINTS, hidden_dim) * 0.02)
        self.planning_decoder = nn.ModuleList([
            PlanningDecoderLayer(hidden_dim, attention_heads=attention_heads, dropout=dropout)
            for _ in range(int(plan_decoder_layers))
        ])
        # 分位数只是归一化尺度，不是坐标边界；新规划头允许输出超过 ±1。
        # tanh 仅用于恢复旧 checkpoint 的原始行为，不能直接改变旧模型的输出。
        if plan_output_activation not in ("linear", "tanh"):
            raise ValueError("Unknown plan_output_activation: %s" % plan_output_activation)
        self.plan_output_activation = plan_output_activation
        self.planning_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(),
            nn.Linear(hidden_dim // 2, 3),
            nn.Tanh() if plan_output_activation == "tanh" else nn.Identity(),
        )
        self.action_dim = int(action_dim)
        self.obstacle_action_dim = int(obstacle_action_dim)
        self.plan_decoder_layers = int(plan_decoder_layers)

    def _context_tokens(self, parts, batch_size, device):
        """Pack selected tokens, run self-attention, then return context and spans.

        小学生版：
        这里按障碍物类型区别处理：
        - 静态障碍物不预测运动，直接用 static_context_token 这句总结；
        - 动态障碍物要预测每个目标的未来，所以保留 dynamic_tokens 的逐个目标细节；
        - 不放 static_tokens，避免一堆静态障碍物 token 把注意力挤满；
        - 不放 dynamic_context_token，避免动态障碍物又有细节又有总结，信息重复。
        """
        tokens = [
            parts["ego_token"],
            parts["scalar_token"],
            parts["road_context_token"],
            parts["static_context_token"],
            parts["dynamic_tokens"],
        ]
        masks = [
            torch.ones(batch_size, 1, dtype=torch.bool, device=device),
            torch.ones(batch_size, 1, dtype=torch.bool, device=device),
            parts["road_context_mask"] > 0.5,
            parts["static_context_mask"] > 0.5,
            parts["dynamic_mask"] > 0.5,
        ]
        spans = {}
        cursor = 0
        for name, token in zip(("ego", "scalar", "road", "static_context", "dynamic"), tokens):
            next_cursor = cursor + token.shape[1]
            spans[name] = slice(cursor, next_cursor)
            cursor = next_cursor
        context = torch.cat(tokens, dim=1)
        context_valid = torch.cat(masks, dim=1)
        for block in self.observation_self_attention:
            context = block(context, context_valid)
        return context, context_valid, spans

    def forward(self, observation):
        parts = self.encoder.encode_parts(observation)
        context, context_valid, spans = self._context_tokens(
            parts, observation.shape[0], observation.device)
        dynamic_tokens = context[:, spans["dynamic"], :]
        dynamic_mask = context_valid[:, spans["dynamic"]]
        obstacle_motion_tokens = self.obstacle_motion_encoder(dynamic_tokens)
        obstacle_motion_tokens = obstacle_motion_tokens * dynamic_mask[..., None]
        obstacle = (self.obstacle_head(obstacle_motion_tokens) * dynamic_mask[..., None]).reshape(observation.shape[0], -1)
        memory = torch.cat([
            context,
            obstacle_motion_tokens,
        ], dim=1)
        memory_valid = torch.cat([
            context_valid,
            dynamic_mask,
        ], dim=1)
        plan_tokens = (self.planning_queries + self.planning_time_embedding).unsqueeze(0).expand(
            observation.shape[0], -1, -1)
        for decoder_layer in self.planning_decoder:
            plan_tokens = decoder_layer(plan_tokens, memory, memory_valid)
        plan = self.planning_head(plan_tokens).reshape(observation.shape[0], -1)
        return {"plan": plan, "obstacle": obstacle}

    def plan(self, observation):
        return self.forward(observation)["plan"]


class QNetwork(nn.Module):
    def __init__(self, observation_dim, action_dim, hidden_dim=256):
        super().__init__()
        self.encoder = ObservationEncoder(observation_dim, hidden_dim)
        self.value = nn.Sequential(
            nn.Linear(hidden_dim + action_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, observation, action):
        return self.value(torch.cat([self.encoder(observation), action], dim=-1))


class TwinCritic(nn.Module):
    def __init__(self, observation_dim, action_dim, hidden_dim=256):
        super().__init__()
        self.q1 = QNetwork(observation_dim, action_dim, hidden_dim)
        self.q2 = QNetwork(observation_dim, action_dim, hidden_dim)

    def forward(self, observation, action):
        return self.q1(observation, action), self.q2(observation, action)

    def q1_value(self, observation, action):
        return self.q1(observation, action)


class ValueNetwork(nn.Module):
    def __init__(self, observation_dim, hidden_dim=256):
        super().__init__()
        self.encoder = ObservationEncoder(observation_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, 1)

    def forward(self, observation):
        return self.value(self.encoder(observation))


def actor_plan_output(actor_output):
    """Return the planning tensor from either a dict output or an old plain tensor."""
    if isinstance(actor_output, dict):
        return actor_output["plan"]
    return actor_output[..., :EGO_ACTION_DIM]


def actor_obstacle_output(actor_output):
    """Return obstacle prediction tensor; old plain tensor keeps backward-compatible split."""
    if isinstance(actor_output, dict):
        return actor_output["obstacle"]
    return actor_output[..., EGO_ACTION_DIM:EGO_ACTION_DIM + DYNAMIC_OBSTACLE_ACTION_DIM]


def planning_bc_loss(plan_prediction, plan_target, waypoint_count=EGO_WAYPOINTS):
    pred = plan_prediction.view(-1, waypoint_count, 3)
    truth = plan_target.view(-1, waypoint_count, 3)
    weights = torch.linspace(1.0, 2.0, waypoint_count, device=pred.device).view(1, -1, 1)
    sl = ((pred[:, :, :2] - truth[:, :, :2]).pow(2) * weights).mean()
    speed = ((pred[:, :, 2] - truth[:, :, 2]).pow(2) * weights[:, :, 0]).mean()
    endpoint = (pred[:, -1, :2] - truth[:, -1, :2]).pow(2).mean()
    pred_delta = pred[:, 1:, :2] - pred[:, :-1, :2]
    truth_delta = truth[:, 1:, :2] - truth[:, :-1, :2]
    shape = (pred_delta - truth_delta).pow(2).mean()
    smoothness = (pred_delta[:, 1:] - pred_delta[:, :-1]).pow(2).mean()
    total = sl + 0.5 * speed + 0.5 * endpoint + 0.2 * shape + 0.02 * smoothness
    return total, {
        "sl": sl,
        "position": sl,
        "speed": speed,
        "endpoint": endpoint,
        "shape": shape,
        "heading": shape,
        "smoothness": smoothness,
    }


def obstacle_prediction_loss(obstacle_prediction, obstacle_target, dynamic_obstacle_masks=None):
    obstacle_pred = obstacle_prediction.view(-1, DYNAMIC_OBSTACLE_COUNT, DYNAMIC_OBSTACLE_FUTURE_STEPS, 2)
    obstacle_truth = obstacle_target.view(-1, DYNAMIC_OBSTACLE_COUNT, DYNAMIC_OBSTACLE_FUTURE_STEPS, 2)
    if dynamic_obstacle_masks is None:
        mask = torch.ones(obstacle_pred.shape[:-1] + (1,), device=obstacle_prediction.device)
    else:
        mask = dynamic_obstacle_masks.to(obstacle_prediction.device).view(
            -1, DYNAMIC_OBSTACLE_COUNT, DYNAMIC_OBSTACLE_FUTURE_STEPS, 1)
    denom = mask.sum().clamp(min=1.0)
    return ((obstacle_pred - obstacle_truth).pow(2) * mask).sum() / denom


def trajectory_bc_loss(actor_output, plan_target, waypoint_count=EGO_WAYPOINTS,
                       obstacle_target=None, dynamic_obstacle_masks=None,
                       obstacle_weight=0.2):
    plan_prediction = actor_plan_output(actor_output)
    total, parts = planning_bc_loss(plan_prediction, plan_target, waypoint_count)
    obstacle_loss = torch.zeros((), device=plan_prediction.device)
    if obstacle_target is not None:
        obstacle_prediction = actor_obstacle_output(actor_output)
        obstacle_loss = obstacle_prediction_loss(
            obstacle_prediction, obstacle_target,
            dynamic_obstacle_masks=dynamic_obstacle_masks)
        total = total + obstacle_weight * obstacle_loss
    parts["obstacle_prediction"] = obstacle_loss
    return total, parts
