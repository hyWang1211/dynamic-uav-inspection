"""随机风场实例及其名义时间尺度的生成。"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np

from dynamic_uav.config import ExperimentConfig, WindConfig

from .blade_failure import sample_blade_alerts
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
    seed: int | None  # 单独生成实例时的种子，连续随机数流生成的实例为 None
    # 与真实风使用同一时间网格。只有预估序列可以作为未来风信息使用。
    forecast_wind_series: np.ndarray | None = None
    # 用于评估分解。每台风机记录 soft/hard/none，旧随机告警实例为 None。
    alert_causes: np.ndarray | None = None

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


def _sample_legacy_wind_series(
    rng: np.random.Generator,
    expected: np.ndarray,
    delta_t: float,
    count: int,
    theta: float,
    sigma: float,
    max_speed: float,
) -> np.ndarray:
    """复现旧配置的二维向量 OU 风与逐步裁剪。"""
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


def _wind_vectors(speed: float | np.ndarray, direction_deg: float | np.ndarray) -> np.ndarray:
    """风向从 +x 轴逆时针量起，将风速和风向转换成二维风向量。"""
    direction = np.deg2rad(direction_deg)
    return np.stack((speed * np.cos(direction), speed * np.sin(direction)), axis=-1)


def _sample_bounded_ou(
    rng: np.random.Generator,
    count: int,
    delta_t: float,
    correlation_time: float,
    stationary_std: float,
    limit: float,
) -> np.ndarray:
    """先按 OU 精确转移生成隐变量，再用 tanh 映射成有界扰动。"""
    if limit == 0.0 or stationary_std == 0.0:
        return np.zeros(count, dtype=np.float64)

    # 隐变量从平稳分布开始。按网格间隔离散后，创新项的标准差为
    # stationary_std * sqrt(1 - exp(-2 * delta_t / correlation_time))。
    # expm1 避免网格间隔很小时 1 - exp(...) 的精度损失。
    scaled_step = delta_t / correlation_time
    decay = math.exp(-scaled_step)
    innovation_std = stationary_std * math.sqrt(-math.expm1(-2.0 * scaled_step))
    latent = rng.normal(0.0, stationary_std)
    innovations = rng.normal(0.0, innovation_std, size=count - 1)
    disturbance = np.empty(count, dtype=np.float64)
    disturbance[0] = limit * math.tanh(latent / limit)
    for index, innovation in enumerate(innovations, start=1):
        latent = decay * latent + innovation
        disturbance[index] = limit * math.tanh(latent / limit)
    return disturbance


def _sample_forecast_wind(
    rng: np.random.Generator,
    config: WindConfig,
    delta_t: float,
    time_horizon: float,
    count: int,
) -> tuple[np.ndarray, np.ndarray]:
    """返回 v4.2 §1.6 的确定性预估曲线和带扰动的真实风序列。"""
    phase = 2.0 * math.pi * np.arange(count) * (delta_t / time_horizon)
    forecast_speed = config.speed_center + config.speed_amplitude * np.cos(phase)
    forecast_direction = (
        config.direction_center_deg + config.direction_amplitude_deg * np.sin(phase)
    )
    speed_noise = _sample_bounded_ou(
        rng,
        count,
        delta_t,
        config.correlation_time_seconds,
        stationary_std=config.speed_stationary_std,
        limit=config.speed_noise_limit,
    )
    direction_noise = _sample_bounded_ou(
        rng,
        count,
        delta_t,
        config.correlation_time_seconds,
        stationary_std=config.direction_stationary_std_deg,
        limit=config.direction_noise_limit_deg,
    )
    forecast = _wind_vectors(forecast_speed, forecast_direction)
    actual = _wind_vectors(forecast_speed + speed_noise, forecast_direction + direction_noise)
    return forecast, actual


def generate_instance(
    cfg: ExperimentConfig,
    seed: int | None = None,
    *,
    rng: np.random.Generator | None = None,
) -> WindFarmInstance:
    """生成随机实例，但使用配置级的固定总时域与网格数。

    用户直接给定 ``T_max = task_horizon_hours * 3600`` 和
    ``N_max = num_time_grids``，再由 ``delta_t = T_max / N_max`` 唯一确定
    决策网格间隔。同一配置下的所有实例共用这组时间参数。

    训练和评估可以传入已初始化的随机数流，直接从其当前位置取样。
    单独画图和复现历史实例时，可指定单个实例的种子。
    """
    if rng is None:
        seed = cfg.training.seed if seed is None else int(seed)
        rng = np.random.default_rng(seed)
    elif seed is not None:
        raise ValueError("生成实例时只能指定 seed 或 rng 其中之一。")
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
    # 告警只在总任务时域的前一部分产生。先对齐到整数网格，
    # 再转换为连续时间，保证 H 与决策网格严格一致。
    horizon_grids = max(1, min(max_grid, int(round(dc.alert_horizon_ratio * max_grid))))
    alert_horizon = horizon_grids * delta_t

    blade_failure = cfg.blade_failure
    alert_times = np.full(n, np.inf, dtype=np.float64)
    if blade_failure is None:
        # 旧配置先采样告警再采样风，按原随机数调用顺序复现历史实例。
        has_alert = rng.random(n) < ic.alert_probability
        alert_times[has_alert] = rng.uniform(0.0, alert_horizon, int(has_alert.sum()))
    # 网格含终点样本，另外保留两格用于边界读取。
    wind_count = max_grid + 3
    forecast_wind_series = None
    if cfg.wind is None:
        angle = math.radians(ic.mean_wind_direction_deg)
        expected = ic.mean_wind_speed * np.array([math.cos(angle), math.sin(angle)], dtype=np.float64)
        expected = clip_wind(expected, pc.max_wind_speed)
        wind_series = _sample_legacy_wind_series(
            rng,
            expected,
            delta_t,
            wind_count,
            ic.wind_theta,
            ic.wind_sigma,
            pc.max_wind_speed,
        )
    else:
        expected = _wind_vectors(cfg.wind.speed_center, cfg.wind.direction_center_deg)
        forecast_wind_series, wind_series = _sample_forecast_wind(
            rng, cfg.wind, delta_t, time_horizon, wind_count
        )
    alert_causes = None
    if blade_failure is not None:
        # 实际风先生成，再驱动叶片损伤与偏航。修改叶片参数时，同一
        # 实例种子的风和位置不会随损伤采样过程变化。
        alert_times, alert_causes = sample_blade_alerts(
            rng, blade_failure, wind_series, delta_t, horizon_grids, n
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
        forecast_wind_series=forecast_wind_series,
        alert_causes=alert_causes,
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

