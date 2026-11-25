"""随机风场实例及其名义时间尺度的生成。"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from dynamic_uav.config import ExperimentConfig

from .physics import clip_wind, worst_case_travel_time


@dataclass
class WindFarmInstance:
    """一个完整且可复现实验实例。

    告警时刻和风轨迹在回合开始前已经由环境采样，但策略只能通过当前观测
    逐步看到它们。保存随机轨迹并不意味着把未来信息放入 observation。
    """

    turbine_positions: np.ndarray
    nest_position: np.ndarray
    num_uavs: int
    tau_bar: float
    delta_t: float
    time_horizon: float
    alert_horizon: float
    max_grid: int
    alert_times: np.ndarray
    expected_wind: np.ndarray
    wind_series: np.ndarray
    seed: int

    @property
    def num_turbines(self) -> int:
        return int(self.turbine_positions.shape[0])

    def wind_at(self, time: float) -> np.ndarray:
        """返回指定时刻对应的网格风向量。"""
        index = int(round(time / self.delta_t))
        index = min(max(index, 0), len(self.wind_series) - 1)
        return self.wind_series[index].copy()

    def clone(self) -> "WindFarmInstance":
        return copy.deepcopy(self)

def _layout(rng: np.random.Generator, n: int, radius: float, kind: str) -> np.ndarray:
    """生成风机二维坐标，机巢固定在原点。

    新实验统一使用 ``random``：每台风机独立地在半径为 ``radius`` 的
    圆盘内按面积均匀采样。角度服从 ``U(0, 2π)``，半径使用
    ``radius * sqrt(U(0, 1))``；平方根变换避免样本在圆心附近过密。

    这里有意不设置风机之间的最小间距，也不执行拒绝采样。因此，每个
    实例只由随机种子、风机数和风场半径决定，符合随机合成实例的设定。
    旧布局分支暂时保留，仅用于读取和复现历史实验配置。
    """
    if kind == "random":
        angle = rng.uniform(0.0, 2.0 * math.pi, n)
        radial = radius * np.sqrt(rng.uniform(0.0, 1.0, n))
        return np.column_stack((radial * np.cos(angle), radial * np.sin(angle)))

    # 以下分支仅用于兼容旧的 config.json；新训练配置不再使用它们。
    if kind == "mixed":
        kind = rng.choice(["uniform", "clustered", "grid"]).item()
    if kind == "uniform":
        angle = rng.uniform(0.0, 2.0 * math.pi, n)
        # sqrt(U) 使圆盘上的面积密度均匀，并避开与机巢完全重合。
        radial = radius * np.sqrt(rng.uniform(0.05**2, 1.0, n))
        return np.column_stack((radial * np.cos(angle), radial * np.sin(angle)))
        # points = np.column_stack((radial * np.cos(angle), radial * np.sin(angle)))

    if kind == "clustered":
        centers = rng.uniform(-0.65 * radius, 0.65 * radius, size=(3, 2))
        labels = rng.integers(0, len(centers), size=n)
        points = centers[labels] + rng.normal(0.0, 0.12 * radius, size=(n, 2))
        norms = np.linalg.norm(points, axis=1)
        too_far = norms > radius
        points[too_far] *= (radius / norms[too_far])[:, None]
        return points
    if kind == "grid":
        side = int(math.ceil(math.sqrt(n)))
        axis = np.linspace(-0.75 * radius, 0.75 * radius, side)
        xx, yy = np.meshgrid(axis, axis)
        points = np.column_stack((xx.ravel(), yy.ravel()))[:n]
        return points + rng.normal(0.0, 0.015 * radius, size=points.shape)
        # points = points + rng.normal(0.0, 0.015 * radius, size=points.shape)


    # ===== DEBUG 画图，调试完删掉这段 =====
    # import matplotlib.pyplot as plt
    # plt.scatter(points[:, 0], points[:, 1], s=40, label=kind)
    # plt.scatter([0], [0], s=150, c="r", marker="*", label="nest")
    # plt.axis("equal"); plt.grid(alpha=0.3); plt.legend(); plt.title(kind)
    # plt.show()
    # ===== DEBUG 结束 =====
    
    raise ValueError(f"未知布局类型: {kind}")


def _sample_wind_series(
    rng: np.random.Generator,
    expected: np.ndarray,
    delta_t: float,
    count: int,
    theta: float,
    sigma: float,
    max_speed: float,
) -> np.ndarray:
    """用离散 OU 转移生成网格风轨迹，再强制满足风速上界。"""
    result = np.zeros((count, 2), dtype=np.float64)
    result[0] = clip_wind(expected + rng.normal(0.0, sigma, size=2), max_speed)
    decay = math.exp(-theta * delta_t)
    # OU 精确转移的标准差；theta 极小时退化为布朗增量形式。
    noise_scale = sigma * math.sqrt((1.0 - decay * decay) / max(2.0 * theta, 1.0e-12))
    for idx in range(1, count):
        proposal = expected + decay * (result[idx - 1] - expected) + rng.normal(0.0, noise_scale, 2)
        result[idx] = clip_wind(proposal, max_speed)

    # # ===== DEBUG 画图，调试完删掉这段 =====
    # import matplotlib.pyplot as plt
    # t = np.arange(count) * delta_t
    # speed = np.linalg.norm(result, axis=1)
    # fig, ax = plt.subplots(1, 3, figsize=(15, 4))

    # ax[0].plot(t, result[:, 0], label="wx")
    # ax[0].plot(t, result[:, 1], label="wy")
    # ax[0].axhline(expected[0], ls="--", c="gray", lw=0.8)
    # ax[0].axhline(expected[1], ls="--", c="gray", lw=0.8)
    # ax[0].set_title("components"); ax[0].legend(); ax[0].grid(alpha=0.3)

    # ax[1].plot(t, speed, c="tab:green")
    # ax[1].axhline(max_speed, ls="--", c="r", lw=0.8, label="max_speed")
    # ax[1].axhline(np.linalg.norm(expected), ls="--", c="gray", lw=0.8, label="|expected|")
    # ax[1].set_title("speed"); ax[1].legend(); ax[1].grid(alpha=0.3)

    # ax[2].plot(result[:, 0], result[:, 1], lw=0.8, alpha=0.7)
    # ax[2].scatter(result[0, 0], result[0, 1], c="tab:blue", s=40, label="start")
    # ax[2].scatter(result[-1, 0], result[-1, 1], c="tab:red", s=40, label="end")
    # ax[2].scatter(*expected, marker="*", s=150, c="k", label="expected")
    # ax[2].set_aspect("equal"); ax[2].set_title("phase"); ax[2].legend(); ax[2].grid(alpha=0.3)

    # plt.tight_layout(); plt.show()
    # # ===== DEBUG 结束 =====


    
    return result


def generate_instance(cfg: ExperimentConfig, seed: Optional[int] = None) -> WindFarmInstance:
    """生成随机实例，但使用配置级的固定总时域与网格数。

    用户直接给定 ``T_max = task_horizon_hours * 3600`` 和
    ``N_max = num_time_grids``，再由 ``delta_t = T_max / N_max`` 唯一确定
    决策网格间隔。同一配置下的所有实例共用这组时间参数。
    """
    seed = cfg.training.seed if seed is None else int(seed)
    rng = np.random.default_rng(seed)
    ic, pc, dc = cfg.instance, cfg.physics, cfg.decision
    # 实体数量固定，使不同并行环境可以直接堆叠为 [B, N, ...] 和
    # [B, M, ...]，而无需对风机或 UAV 做额外 padding。
    n = ic.num_turbines
    m = ic.num_uavs
    positions = _layout(rng, n, ic.field_radius, ic.layout).astype(np.float64)
    nest = np.zeros(2, dtype=np.float64)

    tau_bar = float(np.mean(np.linalg.norm(positions - nest, axis=1)) / pc.air_speed)
    time_horizon = dc.task_horizon_hours * 3600.0
    max_grid = dc.num_time_grids
    delta_t = time_horizon / max_grid
    angle = math.radians(ic.mean_wind_direction_deg)
    expected = ic.mean_wind_speed * np.array([math.cos(angle), math.sin(angle)], dtype=np.float64)
    expected = clip_wind(expected, pc.max_wind_speed)

    # 告警只在总任务时域的前一部分产生。先对齐到整数网格，
    # 再转换为连续时间，保证 H 与决策网格严格一致。
    horizon_grids = max(1, min(max_grid, int(round(dc.alert_horizon_ratio * max_grid))))
    alert_horizon = horizon_grids * delta_t

    has_alert = rng.random(n) < ic.alert_probability
    alert_times = np.full(n, np.inf, dtype=np.float64)
    alert_times[has_alert] = rng.uniform(0.0, alert_horizon, int(has_alert.sum()))
    # 加两格以支持终止边界上的读取。
    wind_series = _sample_wind_series(
        rng,
        expected,
        delta_t,
        max_grid + 3,
        ic.wind_theta,
        ic.wind_sigma,
        pc.max_wind_speed,
    )
    instance = WindFarmInstance(
        turbine_positions=positions,
        nest_position=nest,
        num_uavs=m,
        tau_bar=tau_bar,
        delta_t=delta_t,
        time_horizon=time_horizon,
        alert_horizon=alert_horizon,
        max_grid=max_grid,
        alert_times=alert_times,
        expected_wind=expected,
        wind_series=wind_series,
        seed=seed,
    )

    # 模型文档假设每台风机至少能由满电 UAV 安全访问；不满足时立即拒绝实例。
    reserve = pc.hover_power * ((pc.emergency_service_time - pc.normal_service_time) + delta_t)
    # 使用“二维数组 + 显式行切片”而不是直接遍历 ndarray。两种写法的运行
    # 结果相同，但显式 ``positions[idx, :]`` 能让 Pylance 确认传入的是二维
    # 坐标向量，而不会把迭代元素错误推断为 numpy.float64 标量。
    worst_required = max(
        pc.flight_power
        * 2.0
        * worst_case_travel_time(
            nest,
            positions[turbine_idx, :],
            pc.air_speed,
            pc.max_wind_speed,
        )
        + pc.hover_power * pc.emergency_service_time
        + reserve
        for turbine_idx in range(positions.shape[0])
    )
    if worst_required > pc.battery_capacity + 1.0e-6:
        raise ValueError(
            "生成实例不满足满电访问可行性：请增大 battery_capacity、缩小 field_radius 或降低功率。"
        )
    return instance

