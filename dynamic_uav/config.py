"""项目配置的类型定义与 YAML 读取。

方法文档中的物理参数、实例参数和 PPO 参数分别放在独立的数据类中，
避免训练脚本中出现难以追踪的魔法数字。读取配置后会立即做一致性检查，
使诸如 ``v <= w_max`` 这类会破坏旅行时间定义的问题尽早暴露。
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, TypeVar

import yaml


@dataclass
class PhysicsConfig:
    air_speed: float = 15.0
    max_wind_speed: float = 6.0
    flight_power: float = 220.0
    hover_power: float = 180.0
    battery_capacity: float = 800_000.0
    normal_service_time: float = 120.0
    emergency_service_time: float = 240.0
    emergency_window: float = 600.0
    charge_time: float = 600.0


@dataclass
class DecisionConfig:
    # 一个回合覆盖的总任务时域（小时），即 T_max。
    task_horizon_hours: float = 2.0
    # 把整个任务时域等分成固定数量的决策网格，即 N_max。
    num_time_grids: int = 240
    wait_slots: tuple[int, ...] = (1, 2, 4, 8, 16)
    alert_horizon_ratio: float = 0.7
    lateness_weight: float = 2.0
    # 常规任务从回合开始到“首次服务开始或升级为紧急任务”为止的累计
    # 等待时间权重。该项让策略为推迟常规任务付出代价，避免机巢等待
    # 在告警期内成为完全免费的退化策略。
    normal_delay_weight: float = 0.05
    # Only active W actions issued away from the nest use this cost. Waiting
    # at the nest and unavoidable passive hovering are deliberately excluded.
    field_wait_weight: float = 0.1


@dataclass
class InstanceConfig:
    # MAPT 式批量训练要求同一批次中的实体张量形状一致，因此不再为每个
    # 回合随机采样规模。位置、告警和风仍然逐实例随机生成。
    num_turbines: int = 40
    num_uavs: int = 4
    # 新实例统一使用二维圆盘内的独立随机坐标；旧布局名仅为复现实验保留。
    layout: str = "random"
    field_radius: float = 3_000.0
    rng_mode: str = "stream"
    # 旧实例的独立随机告警概率。启用 blade_failure 时，告警由叶片状态生成。
    alert_probability: float = 0.35
    # 旧版二维 OU 风的参数，用于复现没有 wind 配置段的历史实验。
    mean_wind_speed: float = 3.0
    mean_wind_direction_deg: float = 0.0
    wind_theta: float = 0.01
    wind_sigma: float = 0.35


@dataclass
class WindConfig:
    """v4.2 §1.6 的预估风曲线及有界 OU 扰动参数。"""

    speed_center: float = 8.0
    speed_amplitude: float = 4.0
    direction_center_deg: float = 180.0
    direction_amplitude_deg: float = 30.0
    speed_noise_limit: float = 1.5
    speed_stationary_std: float = 0.6
    direction_noise_limit_deg: float = 10.0
    direction_stationary_std_deg: float = 4.0
    correlation_time_seconds: float = 600.0

    @property
    def speed_upper_bound(self) -> float:
        return self.speed_center + self.speed_amplitude + self.speed_noise_limit

    def validate(self, max_wind_speed: float) -> None:
        if not all(math.isfinite(value) for value in vars(self).values()):
            raise ValueError("wind 配置参数必须为有限数值。")
        if self.correlation_time_seconds <= 0:
            raise ValueError("wind.correlation_time_seconds 必须为正。")
        if min(
            self.speed_amplitude,
            self.direction_amplitude_deg,
            self.speed_noise_limit,
            self.speed_stationary_std,
            self.direction_noise_limit_deg,
            self.direction_stationary_std_deg,
        ) < 0:
            raise ValueError("风曲线振幅、扰动上限和平稳标准差不能为负。")
        if self.speed_center < self.speed_amplitude + self.speed_noise_limit:
            raise ValueError("风速中心值必须至少等于曲线振幅与扰动上限之和。")
        if not self.speed_upper_bound <= max_wind_speed:
            raise ValueError(
                f"physics.max_wind_speed 必须覆盖风过程上界 {self.speed_upper_bound:g} m/s。"
            )


@dataclass
class BladeFailureConfig:
    """等效叶片损伤、偏航跟踪与竞争失效的仿真参数。"""

    reference_wind_speed: float = 10.0  # m/s，归一化软失效载荷
    yaw_time_constant_seconds: float = 180.0
    soft_crosswind_weight: float = 2.0  # 1 表示仅依赖风速大小
    hard_crosswind_weight: float = 1.5
    base_damage_rate: float = 0.0075  # 1/s，Gamma 形状参数的基础增长率
    damage_scale: float = 0.02  # Gamma 分布的尺度参数
    damage_rate_log_std: float = 0.2  # 风机个体退化速率乘子的对数标准差
    initial_damage_alpha: float = 2.5  # 初始归一化损伤的 Beta 分布参数
    initial_damage_beta: float = 3.0
    undamaged_wind_limit: float = 23.0  # m/s，未损伤叶片的等效耐受风速
    strength_decay: float = 0.55  # 单位归一化损伤导致的耐受风速降幅比例

    def validate(self) -> None:
        for name, value in vars(self).items():
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"blade_failure.{name} 必须为非负有限数值。")
        for name in (
            "reference_wind_speed",
            "yaw_time_constant_seconds",
            "damage_scale",
            "initial_damage_alpha",
            "initial_damage_beta",
            "undamaged_wind_limit",
        ):
            if getattr(self, name) == 0.0:
                raise ValueError(f"blade_failure.{name} 必须为正。")
        if self.strength_decay >= 1.0:
            raise ValueError("blade_failure.strength_decay 必须小于 1。")


@dataclass
class ModelConfig:
    embedding_dim: int = 128
    num_heads: int = 4
    encoder_layers: int = 3
    decoder_layers: int = 2
    dropout: float = 0.0
    ff_multiplier: int = 4
    action_head: str = "hierarchical"
    hierarchical_pointer_mode: str = "separate"


@dataclass
class TrainingConfig:
    seed: int = 7
    device: str = "auto"
    updates: int = 500
    rollout_episodes: int = 64
    ppo_epochs: int = 2
    minibatch_size: int = 256
    learning_rate: float = 1.0e-4
    warmup_updates: int = 10
    clip_epsilon: float = 0.2
    gae_lambda: float = 0.95
    value_coef: float = 0.7
    entropy_coef: float = 0.02
    max_grad_norm: float = 1.0
    checkpoint_interval: int = 25
    log_interval: int = 1
    valuenorm_beta: float = 0.999


@dataclass
class EvaluationConfig:
    episodes: int = 20
    deterministic: bool = True
    plot_episodes: int = 3


@dataclass
class ExperimentConfig:
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    decision: DecisionConfig = field(default_factory=DecisionConfig)
    instance: InstanceConfig = field(default_factory=InstanceConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    wind: WindConfig | None = None
    blade_failure: BladeFailureConfig | None = None

    def validate(self) -> None:
        """检查方法成立所需的基本参数条件。"""
        p, d, i, m, t = self.physics, self.decision, self.instance, self.model, self.training
        if p.air_speed <= p.max_wind_speed:
            raise ValueError("air_speed 必须严格大于 max_wind_speed，才能保证最坏逆风速度为正。")
        if self.wind is not None:
            self.wind.validate(p.max_wind_speed)
        if self.blade_failure is not None:
            self.blade_failure.validate()
        if p.emergency_service_time < p.normal_service_time:
            raise ValueError("emergency_service_time 不能小于 normal_service_time。")
        if any(x <= 0 for x in (p.battery_capacity, p.flight_power, p.hover_power, p.emergency_window)):
            raise ValueError("电量、功率和紧急时间窗必须为正。")
        if d.task_horizon_hours <= 0 or d.num_time_grids <= 0:
            raise ValueError("task_horizon_hours 和 num_time_grids 必须为正。")
        if not (0.0 < d.alert_horizon_ratio <= 1.0):
            raise ValueError("alert_horizon_ratio 必须位于 (0, 1] 内。")
        if not d.wait_slots or any(r <= 0 for r in d.wait_slots):
            raise ValueError("全部等待槽数必须为正。")
        if any(
            weight < 0
            for weight in (
                d.lateness_weight,
                d.normal_delay_weight,
                d.field_wait_weight,
            )
        ):
            raise ValueError(
                "lateness_weight、normal_delay_weight 和 field_wait_weight 不能为负数。"
            )
        if tuple(sorted(set(d.wait_slots))) != tuple(d.wait_slots):
            raise ValueError("wait_slots 必须严格递增且无重复。")
        if i.num_turbines <= 0 or i.num_uavs <= 0:
            raise ValueError("num_turbines 与 num_uavs 必须为正。")
        if i.layout not in {"random", "mixed", "uniform", "clustered", "grid"}:
            raise ValueError(
                "layout 必须为 random；mixed/uniform/clustered/grid 仅用于复现旧实验。"
            )
        if i.rng_mode not in {"stream", "per_episode"}:
            raise ValueError("instance.rng_mode 必须为 stream 或 per_episode。")
        if m.action_head not in {"hierarchical", "flat"}:
            raise ValueError("model.action_head 必须为 hierarchical 或 flat。")
        if m.hierarchical_pointer_mode not in {"shared", "separate"}:
            raise ValueError("model.hierarchical_pointer_mode 必须为 shared 或 separate。")
        if m.embedding_dim % m.num_heads != 0:
            raise ValueError("embedding_dim 必须能被 num_heads 整除。")
        if t.rollout_episodes <= 0 or t.minibatch_size <= 0:
            raise ValueError("rollout_episodes 与 minibatch_size 必须为正。")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


_ConfigT = TypeVar("_ConfigT")


def _merge_dataclass(cls: type[_ConfigT], values: Dict[str, Any] | None) -> _ConfigT:
    return cls(**(values or {}))


def load_config(path: str | Path) -> ExperimentConfig:
    """从 YAML 文件读取实验配置。未知字段由数据类构造器直接报错。"""
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    wind_values = raw.get("wind")
    blade_failure_values = raw.get("blade_failure")
    decision_values = dict(raw.get("decision") or {})
    # YAML 会把 tuple 读成 list；在构造决策配置前恢复不可变的等待档位。
    if "wait_slots" in decision_values:
        decision_values["wait_slots"] = tuple(decision_values["wait_slots"])
    instance_values = dict(raw.get("instance") or {})
    # 老配置按回合编号派生种子，缺少该字段时保留历史实例序列。
    instance_values.setdefault("rng_mode", "per_episode")
    model_values = dict(raw.get("model") or {})
    # 此字段加入前保存的配置对应旧版共享指针及其 checkpoint 参数名。
    model_values.setdefault("hierarchical_pointer_mode", "shared")
    cfg = ExperimentConfig(
        physics=_merge_dataclass(PhysicsConfig, raw.get("physics")),
        decision=_merge_dataclass(DecisionConfig, decision_values),
        instance=_merge_dataclass(InstanceConfig, instance_values),
        model=_merge_dataclass(ModelConfig, model_values),
        training=_merge_dataclass(TrainingConfig, raw.get("training")),
        evaluation=_merge_dataclass(EvaluationConfig, raw.get("evaluation")),
        wind=WindConfig(**wind_values) if wind_values is not None else None,
        blade_failure=(
            BladeFailureConfig(**blade_failure_values) if blade_failure_values is not None else None
        ),
    )
    cfg.validate()
    return cfg

