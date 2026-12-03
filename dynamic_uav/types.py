"""环境、策略与训练器共享的轻量数据结构。"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Dict, List, Optional

import numpy as np


class TurbineStatus(IntEnum):
    """与方法文档 3.3 节五维 one-hot 一一对应。"""

    PENDING_NORMAL = 0
    PENDING_EMERGENCY = 1
    LOCKED = 2
    SERVICING = 3
    COMPLETED = 4


class UavMode(IntEnum):
    FLY = 0
    SERVE = 1
    CHARGE = 2
    WAIT = 3


class ActionCategory(IntEnum):
    E = 0
    N = 1
    W = 2
    # 只用于没有决策权的 UAV。它由掩码强制选中，不是可用 UAV 可以
    # 主动选择的第四类动作，也不等同于主动等待 W。
    NO_ACTION = 3


@dataclass(frozen=True)
class Action:
    """分层和平坦策略共用的 UAV 环境动作。

    ``parameter`` 在 E/N 风机动作时为零基风机下标，在 N 返航时为 -1，
    在 W 动作时为等待槽数（1/2/4/8/16），NO_ACTION 时固定为 -1。
    """

    uav_id: int
    category: ActionCategory
    parameter: int

    def to_dict(self) -> Dict[str, int]:
        return {"uav_id": self.uav_id, "category": int(self.category), "parameter": self.parameter}


@dataclass
class Observation:
    """策略所需的特征和硬可行性掩码。

    第一维始终等于固定 UAV 数 M，并与 ``decision_order`` 对齐。可决策 UAV
    排在前面，忙碌 UAV 排在后面；``decision_mask=False`` 的行被强制执行
    NO_ACTION。保存这个对象即可在 PPO 更新时完全重放掩码。
    """

    turbine_features: np.ndarray  # [n, 8]
    uav_features: np.ndarray  # [m, 5]
    global_features: np.ndarray  # [6]
    decision_order: np.ndarray  # [m]，可决策 UAV 在前，NO_ACTION UAV 在后
    decision_mask: np.ndarray  # [m]，True 表示该行需要策略产生真实动作
    e_mask: np.ndarray  # [m, n]
    n_mask: np.ndarray  # [m, n + 1]，最后一列是机巢节点 0
    w_mask: np.ndarray  # [m, len(wait_slots)]
    locked_mask: np.ndarray  # [n]，进入本网格前已经在途锁定
    wait_slots: np.ndarray  # [R]
    delta_t: float
    tau_bar: float
    time: float
    alert_horizon: float


@dataclass
class PolicyOutput:
    actions: List[Action]
    log_prob: Any
    value: Any
    entropy: Any
    entropy_parts: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BatchedPolicyOutput:
    """固定实体规模下的批量策略输出。

    ``actions[b]`` 是第 b 个环境中全部 M 架 UAV 的动作，其中忙碌 UAV 的
    项为 NO_ACTION。其余张量第一维均为并行环境/训练样本维 B。
    """

    actions: List[List[Action]]
    log_prob: Any
    value: Any
    entropy: Any
    entropy_parts: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Transition:
    observation: Observation
    actions: List[Action]
    old_log_prob: float
    old_value_normalized: float
    value: float
    reward: float
    done: bool
    advantage: float = 0.0
    return_: float = 0.0


@dataclass
class EpisodeMetrics:
    rollout_steps: int
    total_travel_time: float
    total_active_field_wait_time: float
    total_lateness: float
    total_normal_delay: float
    objective: float
    reward: float
    decisions: int
    truncated: bool
    completed: bool
    joint_decision_rate: float
    mean_joint_size: float


@dataclass
class RouteSegment:
    uav_id: int
    start: np.ndarray
    end: np.ndarray
    departure: float
    arrival: float
    category: ActionCategory
    target: Optional[int]

