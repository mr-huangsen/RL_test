# 【这个文件是做什么的】
# 这是“把未来路径变成车辆控制量”的轨迹跟踪器。
# 横向使用 Pure Pursuit 思路计算转向，纵向使用带积分限幅的 PID 计算加速/制动。
#
# 【你需要直接运行它吗】
# 不需要。env.py 会调用它，让策略输出的 10 个路径点变成短时间控制序列。
# 参数默认值在 config.py 的 TrackerConfig 中。
#
# 【安全提醒】
# 这里输出的是仿真控制量，不应未经独立验证就发送给真实车辆。
# 改 PID、转向符号、限幅或前视距离后运行：
# cd ~/workspace/RL && source .venv/bin/activate
# pytest -q tests/test_dynamics_tracker.py

import numpy as np

from .config import TrackerConfig


class TrajectoryTracker:
    """Pure-pursuit lateral controller plus anti-windup speed PID."""
    def __init__(self, wheelbase=1.0, config=None):
        self.wheelbase = float(wheelbase)
        self.config = config or TrackerConfig()
        self.reset()

    def reset(self):
        self.integral = 0.0
        self.previous_error = 0.0

    def control(self, state, trajectory, dt=None):
        dt = dt or 1.0 / self.config.control_hz
        trajectory = np.asarray(trajectory, dtype=float)
        speed = float(state[3])
        lookahead = self.config.lookahead_base + self.config.lookahead_gain * abs(speed)
        distances = np.linalg.norm(trajectory[:, :2], axis=1)
        candidates = np.where(distances >= lookahead)[0]
        index = int(candidates[0]) if len(candidates) else len(trajectory) - 1
        target = trajectory[index]
        alpha = np.arctan2(target[1], target[0])
        steer = np.arctan2(2.0 * self.wheelbase * np.sin(alpha), max(distances[index], 1e-3))
        steer = float(np.clip(steer, -self.config.max_steer_rad, self.config.max_steer_rad))

        target_speed = float(target[2])
        error = target_speed - speed
        proposed_integral = np.clip(self.integral + error * dt, -self.config.integral_limit, self.config.integral_limit)
        derivative = (error - self.previous_error) / max(dt, 1e-6)
        effort = (self.config.speed_kp * error + self.config.speed_ki * proposed_integral +
                  self.config.speed_kd * derivative)
        acceleration = float(np.clip(effort, -self.config.max_brake, self.config.max_accel))
        saturated = acceleration != effort
        if not saturated or np.sign(error) != np.sign(effort):
            self.integral = proposed_integral
        self.previous_error = error
        brake = max(-acceleration, 0.0)
        commanded_speed = 0.0 if brake > 0 else target_speed
        return np.array([commanded_speed, steer, brake], dtype=float)
