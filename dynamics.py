# 【这个文件是做什么的】
# 这里实现简化的运动学单轨车辆模型，并负责从真实 egocar 日志估计车辆参数。
# 模型根据速度、转向和制动推算下一时刻的 x、y、yaw、speed。
#
# 【你需要直接运行它吗】
# 不需要。本文件是 dataset、env 和 vehicle-calibrate 命令调用的工具模块。
# 想标定参数请执行：
# cd ~/workspace/RL && source .venv/bin/activate
# vehicle-calibrate --data-dir data --output artifacts/vehicle_model.json
#
# 【重要提醒】
# 这是简化模型，不是真车完整动力学。输出只能用于回放验证和保守实验，
# 不能因为仿真分数高就直接部署到真实车辆。修改后运行 test_dynamics_tracker.py。

from dataclasses import asdict, dataclass
from typing import Dict, Iterable, Tuple

import numpy as np

from .geometry import wrap_angle


@dataclass
class VehicleModelParams:
    wheelbase: float = 1.0
    steering_scale: float = 1.0
    steering_bias: float = 0.0
    steering_delay_steps: int = 0
    speed_tau: float = 0.5
    brake_gain: float = 0.5

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


def calibrate_vehicle_model(ego_frame, max_delay_steps=15):
    """Robustly estimate command mapping, wheelbase and longitudinal response."""
    command = np.deg2rad(ego_frame["control_angle"].values.astype(float))
    steer = ego_frame["steer"].values.astype(float)
    best = None
    for delay in range(max_delay_steps + 1):
        x = command[:-delay or None]
        y = steer[delay:]
        valid = np.isfinite(x) & np.isfinite(y)
        if valid.sum() < 20:
            continue
        design = np.column_stack([x[valid], np.ones(valid.sum())])
        coef = np.linalg.lstsq(design, y[valid], rcond=None)[0]
        residual = np.median(np.abs(y[valid] - design.dot(coef)))
        if best is None or residual < best[0]:
            best = (residual, delay, coef)
    _, delay, coef = best

    v = ego_frame["vx"].values.astype(float)
    yaw_rate = ego_frame["yaw_rate"].values.astype(float)
    valid = (np.abs(v) > 0.25) & (np.abs(yaw_rate) > 0.01) & (np.abs(steer) > 0.01)
    wheelbase_samples = v[valid] * np.tan(steer[valid]) / yaw_rate[valid]
    wheelbase_samples = wheelbase_samples[np.isfinite(wheelbase_samples)]
    wheelbase_samples = wheelbase_samples[(wheelbase_samples > 0.2) & (wheelbase_samples < 10.0)]
    wheelbase = float(np.median(wheelbase_samples)) if len(wheelbase_samples) else 1.0

    timestamps = ego_frame["timestamp"].values.astype("datetime64[ns]").astype(np.int64) / 1e9
    dt = np.diff(timestamps)
    dv = np.diff(v)
    cmd = ego_frame["control_speed"].values.astype(float)[:-1]
    brake = ego_frame["control_brk_press"].values.astype(float)[:-1]
    valid = (dt > 0.005) & (dt < 0.1) & np.isfinite(dv)
    response = (cmd - v[:-1])
    design = np.column_stack([response[valid], -brake[valid] * np.sign(v[:-1][valid])])
    target = dv[valid] / dt[valid]
    coef_long = np.linalg.lstsq(design, target, rcond=None)[0] if valid.sum() > 20 else [2.0, 0.5]
    tau = float(np.clip(1.0 / max(coef_long[0], 0.05), 0.05, 5.0))
    brake_gain = float(np.clip(coef_long[1], 0.0, 10.0))
    return VehicleModelParams(
        wheelbase=wheelbase, steering_scale=float(coef[0]), steering_bias=float(coef[1]),
        steering_delay_steps=int(delay), speed_tau=tau, brake_gain=brake_gain,
    )


def validate_vehicle_model(ego_frame, params, horizon_seconds=2.0, stride=250):
    """Evaluate command-driven two-second rollouts without crossing log gaps."""
    values = ego_frame.reset_index(drop=True)
    timestamps = values["timestamp"].values.astype("datetime64[ns]").astype(np.int64) / 1e9
    command_angle = np.deg2rad(values["control_angle"].values.astype(float))
    mapped_steer = params.steering_scale * command_angle + params.steering_bias
    delay = int(params.steering_delay_steps)
    if delay:
        mapped_steer = np.concatenate([np.repeat(mapped_steer[0], delay), mapped_steer[:-delay]])
    position_errors, final_errors, yaw_errors, speed_errors = [], [], [], []
    windows = 0
    for start in range(0, len(values) - 2, stride):
        state = values.loc[start, ["x", "y", "yaw", "vx"]].values.astype(float)
        local_position_errors = []
        end = start
        for index in range(start, len(values) - 1):
            dt = float(timestamps[index + 1] - timestamps[index])
            if dt <= 0 or dt > 0.1 or timestamps[index + 1] - timestamps[start] > horizon_seconds + 0.03:
                break
            model = BicycleModel(params, dt=dt)
            control = [values.control_speed.iloc[index], mapped_steer[index], values.control_brk_press.iloc[index]]
            state = model.step(state, control)
            actual = values.loc[index + 1, ["x", "y", "yaw", "vx"]].values.astype(float)
            error = float(np.linalg.norm(state[:2] - actual[:2]))
            position_errors.append(error); local_position_errors.append(error)
            yaw_errors.append(abs(float(wrap_angle(state[2] - actual[2]))))
            speed_errors.append(abs(float(state[3] - actual[3])))
            end = index + 1
        if local_position_errors and timestamps[end] - timestamps[start] > horizon_seconds * 0.8:
            final_errors.append(local_position_errors[-1]); windows += 1
    metrics = {
        "windows": windows,
        "ade": float(np.mean(position_errors)) if position_errors else float("inf"),
        "fde": float(np.mean(final_errors)) if final_errors else float("inf"),
        "yaw_mae": float(np.mean(yaw_errors)) if yaw_errors else float("inf"),
        "speed_mae": float(np.mean(speed_errors)) if speed_errors else float("inf"),
    }
    metrics["model_rl_ready"] = bool(
        windows >= 10 and metrics["ade"] < 0.5 and metrics["fde"] < 1.0 and
        metrics["yaw_mae"] < 0.3 and metrics["speed_mae"] < 0.5
    )
    return metrics


class BicycleModel:
    def __init__(self, params=None, dt=0.02):
        self.params = params or VehicleModelParams()
        self.dt = float(dt)

    def step(self, state, control):
        """Advance [x,y,yaw,v] with [target_speed,wheel_steer,brake]."""
        x, y, yaw, speed = np.asarray(state, dtype=float)
        target_speed, steer, brake = np.asarray(control, dtype=float)
        acceleration = (target_speed - speed) / max(self.params.speed_tau, 1e-3)
        acceleration -= self.params.brake_gain * max(brake, 0.0) * np.sign(speed or target_speed)
        new_speed = speed + acceleration * self.dt
        if speed * new_speed < 0 and abs(target_speed) < abs(speed):
            new_speed = 0.0
        mid_speed = 0.5 * (speed + new_speed)
        yaw_rate = mid_speed / max(self.params.wheelbase, 1e-3) * np.tan(steer)
        mid_yaw = yaw + 0.5 * yaw_rate * self.dt
        return np.array([
            x + mid_speed * np.cos(mid_yaw) * self.dt,
            y + mid_speed * np.sin(mid_yaw) * self.dt,
            float(wrap_angle(yaw + yaw_rate * self.dt)),
            new_speed,
        ])

    def rollout(self, initial_state, controls: Iterable[Tuple[float, float, float]]):
        states = [np.asarray(initial_state, dtype=float)]
        for control in controls:
            states.append(self.step(states[-1], control))
        return np.asarray(states)
