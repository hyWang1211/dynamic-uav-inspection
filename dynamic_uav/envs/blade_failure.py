"""用实际风速、风向和累积损伤生成叶片的首次失效告警。"""

from __future__ import annotations

import math

import numpy as np

from dynamic_uav.config import BladeFailureConfig

from .physics import EPS


def sample_blade_alerts(
    rng: np.random.Generator,
    config: BladeFailureConfig,
    wind_series: np.ndarray,
    delta_t: float,
    alert_grids: int,
    num_turbines: int,
) -> tuple[np.ndarray, np.ndarray]:
    """返回每台风机首次失效的时刻和原因。未失效记为无穷时刻与 ``none``。

    硬失效在实际风样本到达时检查。软失效由相邻网格间的 Gamma 损伤
    增量决定。若跨过阈值，在该区间内线性估计跨越时刻，使模拟器能够
    在网格之间发布告警。每台风机只记录第一次阈值跨越，对应两类失效
    时刻的最小值。未来风样本、损伤和失效时刻只供实例生成使用。
    """
    winds = wind_series[: alert_grids + 1]
    speeds = np.hypot(winds[:, 0], winds[:, 1])
    directions = np.arctan2(winds[:, 1], winds[:, 0])
    damage = rng.beta(config.initial_damage_alpha, config.initial_damage_beta, num_turbines)
    # Beta 分布定义在 (0, 1)，避免极端形状参数在浮点计算中恰好采到 1。
    damage = np.minimum(damage, np.nextafter(1.0, 0.0))
    # 对数正态乘子有正支撑。减去半个方差使其期望为 1，调节异质性时
    # 基础退化率仍可解释为同等风况下的平均速率。
    log_std = config.damage_rate_log_std
    rate_multiplier = rng.lognormal(-0.5 * log_std**2, log_std, num_turbines)
    alert_times = np.full(num_turbines, np.inf)
    alert_causes = np.full(num_turbines, "none", dtype="<U4")

    # 当前模型全场共享一条风，机组初始均对准首个实际风样本，并采用
    # 相同的偏航控制，因此只需推进一个共享机舱朝向。每台叶片的初始
    # 损伤与退化速率独立采样，同一风况下仍可能在不同时刻发生失效。
    heading = float(directions[0])
    yaw_gain = -math.expm1(-delta_t / config.yaw_time_constant_seconds)
    hard_crosswind_scale = math.sqrt(config.hard_crosswind_weight)
    reference = config.reference_wind_speed
    for index, (speed, direction) in enumerate(zip(speeds, directions)):
        time = index * delta_t
        # actual wind 与转子轴线采用同一顺风方向。把角差折回 [-π, π)
        # 来保证跨越 ±π 时沿最短方向调节；近乎无风时暂停偏航。
        yaw_error = (direction - heading + math.pi) % math.tau - math.pi if speed > EPS else 0.0
        axial = speed * math.cos(yaw_error)
        cross = speed * math.sin(yaw_error)
        hard_load = math.hypot(axial, hard_crosswind_scale * cross)
        remaining_limit = config.undamaged_wind_limit * (1.0 - config.strength_decay * damage)
        hard_failure = np.isinf(alert_times) & (hard_load > remaining_limit)
        alert_times[hard_failure] = time
        alert_causes[hard_failure] = "hard"

        if index == alert_grids or np.isfinite(alert_times).all():
            break

        # 用当前实际风估计下一段软失效载荷。Gamma 的均值是形状参数
        # 乘尺度参数，风更强、横风载荷更大或该叶片更易退化时增量更大。
        soft_load = (axial / reference) ** 2 + config.soft_crosswind_weight * (cross / reference) ** 2
        shape = config.base_damage_rate * soft_load * delta_t * rate_multiplier
        increment = rng.gamma(shape, config.damage_scale)
        soft_failure = np.isinf(alert_times) & (damage + increment >= 1.0)
        fraction = (1.0 - damage[soft_failure]) / increment[soft_failure]
        alert_times[soft_failure] = (index + np.minimum(fraction, 1.0)) * delta_t
        alert_causes[soft_failure] = "soft"
        damage += increment

        # 先按当前偏航误差算载荷，再用当期观测更新下一步机舱方向。
        heading = (heading + yaw_gain * yaw_error + math.pi) % math.tau - math.pi

    return alert_times, alert_causes
