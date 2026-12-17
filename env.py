# 【最新修改：2026-10-27】仅同步新版reward调用，停用原四项奖励并补入加速度/车身/OBB。
# 保留既有跟踪器、车辆模型、历史回放、lateral_accel和model_uncertainty诊断惩罚。
# 模拟终态的道路和障碍物先变换到该终态车身坐标，再交给统一reward函数。
# 【这个文件是做什么的】
# 这里提供一个类似 Gymnasium 的车辆轨迹环境 VehicleTrajectoryEnv。
# 策略给出未来 10 个路径点，跟踪器和车辆模型负责模拟短时间运动并计算奖励。
#
# 【你需要直接运行它吗】
# 不需要。它是给后续模型强化学习、诊断和评估代码导入使用的工具模块。
# 如果没有安装 Gymnasium，文件会使用一个轻量兼容类，但正式训练环境应安装 Gymnasium。
#
# 【输入和限制】
# 输入包括新版离线 NPZ、标定车辆模型和 TrajectoryTracker；完整道路折线与障碍物来自历史日志回放。
# 越界判断使用 observation 中的完整左右边界多边形，不再读取道路宽度或最近道路点。
# 因此它不是完整闭环仿真器，不能证明策略在未见场景或真实车辆中安全。
# 修改 step/reset 后应补充测试，并检查 terminated 与 truncated 是否正确。

import numpy as np

from .config import RewardConfig, VehicleFootprintConfig
from .feature_layout import (
    OBSTACLE_COUNT,
    OBSTACLE_FEATURE_COUNT,
    OBSTACLE_SLICE,
    ROAD_POINTS_PER_POLYLINE,
    ROAD_POINT_FEATURE_COUNT,
    ROAD_POLYLINE_COUNT,
    ROAD_POLYLINE_NAMES,
    ROAD_POLYLINE_SLICE,
    SPEED_LIMIT_INDEX,
    DYNAMIC_OBSTACLE_COUNT,
    DYNAMIC_OBSTACLE_HISTORY_STEPS,
    DYNAMIC_OBSTACLE_FEATURE_COUNT,
    DYNAMIC_OBSTACLE_FEATURES,
    DYNAMIC_OBSTACLE_HISTORY_SLICE,
    STATIC_OBSTACLE_FEATURES,
)
from .geometry import global_to_ego, trajectory_geometry
from .rewards import compute_reward

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:  # Lightweight compatibility for data-pipeline-only installations.
    class _Env(object):
        metadata = {}
    class _Box(object):
        def __init__(self, low, high, shape=None, dtype=np.float32):
            self.low = np.full(shape, low, dtype=dtype) if np.isscalar(low) else np.asarray(low, dtype=dtype)
            self.high = np.full(shape, high, dtype=dtype) if np.isscalar(high) else np.asarray(high, dtype=dtype)
            self.shape, self.dtype = self.low.shape, dtype
        def contains(self, value):
            value = np.asarray(value)
            return value.shape == self.shape and np.all(value >= self.low) and np.all(value <= self.high)
    class _Gym(object):
        Env = _Env
    class _Spaces(object):
        Box = _Box
    gym, spaces = _Gym(), _Spaces()


class VehicleTrajectoryEnv(gym.Env):
    """Short-horizon model environment backed by logged road/obstacle context.

    Ego motion is action-dependent through the tracker and bicycle model. Road and
    obstacle context is replayed, so this environment is suitable for diagnostics
    and conservative model training, not final closed-loop validation.
    v6 训练 action 是 s/l/v；调用本环境做跟踪诊断前，应先转成 x/y/v。
    """
    metadata = {"render_modes": []}

    def __init__(self, dataset, vehicle_model, tracker, split="validation", reward_config=None):
        self.dataset = dataset
        self.vehicle_model = vehicle_model
        self.tracker = tracker
        self.split = split
        self.reward_config = reward_config or RewardConfig()
        self._indices = dataset.indices(split)
        if not len(self._indices):
            raise ValueError("Dataset split '%s' is empty" % split)
        self._obs_mean = np.asarray(dataset.metadata["observation_mean"], dtype=np.float32)
        self._obs_std = np.asarray(dataset.metadata["observation_std"], dtype=np.float32)
        center = np.asarray(dataset.metadata["action_center"], dtype=np.float32)
        scale = np.asarray(dataset.metadata["action_scale"], dtype=np.float32)
        self.action_space = spaces.Box(center - 1.5 * scale, center + 1.5 * scale, dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(dataset.observation_dim,), dtype=np.float32)
        self._cursor = None

    def _normalized_obs(self, index):
        return self.dataset.normalize_observation_values(
            self.dataset.arrays["observations"][index])

    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)
        options = options or {}
        requested = options.get("episode_id")
        candidates = self._indices
        if requested is not None:
            mask = self.dataset.arrays["episode_ids"][candidates] == int(requested)
            candidates = candidates[mask]
            if not len(candidates):
                raise ValueError("Episode %s is not present in split %s" % (requested, self.split))
        self._cursor = int(candidates[0] if requested is not None else np.random.choice(candidates))
        self.tracker.reset()
        return self._normalized_obs(self._cursor), {"episode_id": int(self.dataset.arrays["episode_ids"][self._cursor])}

    def _simulate(self, trajectory, initial_speed):
        dt = self.vehicle_model.dt
        steps = max(1, int(round((1.0 / self.dataset.metadata["config"]["decision_hz"]) / dt)))
        state = np.array([0.0, 0.0, 0.0, initial_speed], dtype=float)
        states, controls = [state.copy()], []
        for _ in range(steps):
            local_xy = global_to_ego(trajectory[:, :2], state[0], state[1], state[2])
            local_trajectory = trajectory.copy()
            local_trajectory[:, :2] = local_xy
            control = self.tracker.control(state, local_trajectory, dt)
            state = self.vehicle_model.step(state, control)
            states.append(state.copy())
            controls.append(control)
        return np.asarray(states), np.asarray(controls)

    def step(self, action):
        if self._cursor is None:
            raise RuntimeError("Call reset() before step()")
        trajectory = np.asarray(action, dtype=np.float32)
        if trajectory.shape != self.dataset.action_shape:
            raise ValueError("Expected action shape %r, got %r" % (self.dataset.action_shape, trajectory.shape))
        raw_obs = self.dataset.arrays["observations"][self._cursor]
        simulated, controls = self._simulate(trajectory, float(raw_obs[0]))
        end = simulated[-1]
        speed_limit = float(raw_obs[SPEED_LIMIT_INDEX])
        road = raw_obs[ROAD_POLYLINE_SLICE].reshape(
            ROAD_POLYLINE_COUNT, ROAD_POINTS_PER_POLYLINE, ROAD_POINT_FEATURE_COUNT)
        left = road[ROAD_POLYLINE_NAMES.index("left_boundary_points")]
        right = road[ROAD_POLYLINE_NAMES.index("right_boundary_points")]
        left = left[left[:, ROAD_POINT_FEATURE_COUNT - 1] > 0.5, :2]
        right = right[right[:, ROAD_POINT_FEATURE_COUNT - 1] > 0.5, :2]
        road_polygon = (
            np.vstack([left, right[::-1]])
            if len(left) >= 2 and len(right) >= 2
            else np.empty((0, 2), dtype=np.float32)
        )
        obstacle_block = raw_obs[OBSTACLE_SLICE].reshape(
            OBSTACLE_COUNT, OBSTACLE_FEATURE_COUNT)
        valid = obstacle_block[:, OBSTACLE_FEATURE_COUNT - 1] > 0.5
        geometry_fields = ("relative_x", "relative_y", "heading_cos", "heading_sin", "length", "width")
        objects = [obstacle_block[valid][:, [STATIC_OBSTACLE_FEATURES.index(k) for k in geometry_fields]]]
        history = raw_obs[DYNAMIC_OBSTACLE_HISTORY_SLICE].reshape(
            DYNAMIC_OBSTACLE_COUNT, DYNAMIC_OBSTACLE_HISTORY_STEPS, DYNAMIC_OBSTACLE_FEATURE_COUNT)
        for frames in history:
            usable = frames[frames[:, -1] > 0.5]
            if len(usable):
                objects.append(usable[-1:, [DYNAMIC_OBSTACLE_FEATURES.index(k) for k in geometry_fields]])
        obstacles = np.concatenate(objects, axis=0).astype(np.float64)
        obstacles[:, :2] = global_to_ego(obstacles[:, :2], end[0], end[1], end[2])
        heading = np.arctan2(obstacles[:, 3], obstacles[:, 2]) - end[2]
        obstacles[:, 2], obstacles[:, 3] = np.cos(heading), np.sin(heading)
        _, curvature, lateral_accel = trajectory_geometry(trajectory)
        expert = self.dataset.arrays.get(
            "trajectory_xy_actions",
            self.dataset.arrays["trajectory_actions"])[self._cursor]
        if "trajectory_xy_actions" in self.dataset.arrays:
            out_of_distribution = float(np.mean((trajectory - expert) ** 2))
        else:
            action_scale = np.asarray(self.dataset.metadata["action_scale"])
            out_of_distribution = float(np.mean(((trajectory - expert) / action_scale) ** 2))
        # 原来的参考点/距离阈值和四项奖励停用，统一使用rewards.py。
        # offroad = not bool(len(road_polygon) and point_in_polygon(end[:2], road_polygon))
        # collision = min_distance < self.dataset.metadata["config"]["collision_distance"]
        # "progress": self.reward_config.progress * float(end[0]),
        # "overspeed": -self.reward_config.overspeed * max(abs(end[3]) - speed_limit, 0.0),
        # "curvature": -self.reward_config.curvature * float(np.mean(np.maximum(np.abs(curvature) - self.reward_config.max_curvature, 0.0))),
        duration = (len(simulated) - 1) * self.vehicle_model.dt
        following = {
            "speed": float(end[3]), "speed_limit": speed_limit,
            "acceleration": float((end[3] - raw_obs[0]) / duration),
            "road_polygon_local": global_to_ego(road_polygon, end[0], end[1], end[2]),
        }
        footprint = VehicleFootprintConfig(**self.dataset.metadata.get("reward_footprint_config", {}))
        _, terms, collision, offroad = compute_reward(
            {"obstacles_local": obstacles}, following, trajectory,
            config=self.reward_config, footprint_config=footprint)
        terms.update({
            "lateral_accel": -0.1 * float(np.mean(np.maximum(np.abs(lateral_accel) - 2.0, 0.0))),
            "model_uncertainty": -0.05 * out_of_distribution,
        })
        reward = float(sum(terms.values()))
        current_episode = self.dataset.arrays["episode_ids"][self._cursor]
        next_index = self._cursor + 1
        at_boundary = (next_index >= len(self.dataset) or
                       self.dataset.arrays["episode_ids"][next_index] != current_episode)
        logged_terminal = bool(self.dataset.arrays["terminals"][self._cursor])
        logged_timeout = bool(self.dataset.arrays["timeouts"][self._cursor])
        terminated = bool(collision or offroad or logged_terminal)
        truncated = bool((at_boundary or logged_timeout) and not terminated)
        info = {
            "reference_trajectory": trajectory.copy(), "tracking_controls": controls,
            "simulated_trajectory": simulated, "measured_trajectory": expert.copy(),
            "reward_terms": terms, "collision": collision, "offroad": offroad,
            "model_uncertainty": out_of_distribution,
        }
        if not (terminated or truncated):
            self._cursor = next_index
        return self._normalized_obs(self._cursor), reward, terminated, truncated, info
