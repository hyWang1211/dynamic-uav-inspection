"""项目配置的类型定义与 YAML 读取。

方法文档中的物理参数、实例参数和 PPO 参数分别放在独立的数据类中，
避免训练脚本中出现难以追踪的魔法数字。读取配置后会立即做一致性检查，
使诸如 ``v <= w_max`` 这类会破坏旅行时间定义的问题尽早暴露。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict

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
    alert_probability: float = 0.35
    mean_wind_speed: float = 3.0
    mean_wind_direction_deg: float = 0.0
    wind_theta: float = 0.01
    wind_sigma: float = 0.35


@dataclass
class ModelConfig:
    embedding_dim: int = 128
    num_heads: int = 4
    encoder_layers: int = 3
    decoder_layers: int = 2
    dropout: float = 0.0
    ff_multiplier: int = 4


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

    def validate(self) -> None:
        """检查方法成立所需的基本参数条件。"""
        p, d, i, m, t = self.physics, self.decision, self.instance, self.model, self.training
        if p.air_speed <= p.max_wind_speed:
            raise ValueError("air_speed 必须严格大于 max_wind_speed，才能保证最坏逆风速度为正。")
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
        if m.embedding_dim % m.num_heads != 0:
            raise ValueError("embedding_dim 必须能被 num_heads 整除。")
        if t.rollout_episodes <= 0 or t.minibatch_size <= 0:
            raise ValueError("rollout_episodes 与 minibatch_size 必须为正。")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _merge_dataclass(cls: type, values: Dict[str, Any] | None):
    values = dict(values or {})
    # YAML 会把 tuple 读成 list；数据类允许传入，但这里恢复不可变语义。
    if cls is DecisionConfig and "wait_slots" in values:
        values["wait_slots"] = tuple(values["wait_slots"])
    return cls(**values)


def load_config(path: str | Path) -> ExperimentConfig:
    """从 YAML 文件读取实验配置。未知字段由数据类构造器直接报错。"""
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    cfg = ExperimentConfig(
        physics=_merge_dataclass(PhysicsConfig, raw.get("physics")),
        decision=_merge_dataclass(DecisionConfig, raw.get("decision")),
        instance=_merge_dataclass(InstanceConfig, raw.get("instance")),
        model=_merge_dataclass(ModelConfig, raw.get("model")),
        training=_merge_dataclass(TrainingConfig, raw.get("training")),
        evaluation=_merge_dataclass(EvaluationConfig, raw.get("evaluation")),
    )
    cfg.validate()
    return cfg

