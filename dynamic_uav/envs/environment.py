"""连续物理过程、周期性集中决策的多 UAV 环境。

该环境不是常规的“每个离散步更新一次所有状态”的环境。告警、到达、服务
完成等事件保留连续时间；只有新动作被限制在 ``t_n = n * delta_t`` 上发出。
``step`` 在每个网格都调用一次。可决策 UAV 接收真实动作；正在飞行、服务、
充电或主动等待的 UAV 接收由掩码强制产生的 ``NO_ACTION``。环境不会再跳过
空决策网格，因此每个回合恰好包含 ``N_max`` 个 rollout 时间步。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from dynamic_uav.config import ExperimentConfig
from dynamic_uav.types import (
    Action,
    ActionCategory,
    Observation,
    RouteSegment,
    TurbineStatus,
    UavMode,
)

from .instance import WindFarmInstance
from .physics import EPS, travel_time, worst_case_travel_time


@dataclass
class _Turbine:
    position: np.ndarray
    alert_time: float
    status: TurbineStatus = TurbineStatus.PENDING_NORMAL
    alert_processed: bool = False
    deadline: float = math.inf
    assigned_uav: Optional[int] = None
    visit_kind: Optional[str] = None  # "normal" 或 "emergency"
    service_start: Optional[float] = None
    service_end: Optional[float] = None
    normal_service_start: Optional[float] = None
    normal_completed: bool = False
    alert_handled: bool = False
    alert_response_start: Optional[float] = None


@dataclass
class _Uav:
    position: np.ndarray
    battery: float
    mode: UavMode = UavMode.WAIT
    committed: bool = False
    epsilon: float = 0.0
    target_turbine: Optional[int] = None
    returning_to_nest: bool = False
    arrival_time: Optional[float] = None
    flight_origin: Optional[np.ndarray] = None
    flight_destination: Optional[np.ndarray] = None
    service_turbine: Optional[int] = None


class WindFarmEnv:
    """方法文档 v3 第 1 节给出的序贯决策环境。"""

    def __init__(
        self,
        instance: WindFarmInstance,
        config: ExperimentConfig,
    ) -> None:
        self.instance = instance
        self.config = config
        self.time = 0.0
        self.grid_index = 0
        self.turbines: List[_Turbine] = []
        self.uavs: List[_Uav] = []
        self.route_history: List[RouteSegment] = [] # 记录所有飞行片段
        self.total_travel_time = 0.0     # 本局所有 UAV 的总飞行时间，不含等待
        # 只累计策略主动选择的“场外 W”时长。机巢 W 不需要悬停，
        # 服务结束后到下一网格的被动悬停也不是策略主动选择。
        self.total_active_field_wait_time = 0.0
        self.decision_count = 0          # 本局已发生多少次决策
        self.joint_decision_count = 0    # 记录发生了多少次联合决策
        self.joint_size_sum = 0          # 记录联合决策的总 UAV 数量，用于计算平均联合规模
        self.episode_reward = 0.0        # 一个回合的累计奖励
        self.truncated = False           # 本局是否被截断 (grid_index >= max_grid)
        self._last_observation: Optional[Observation] = None

    @property
    def p(self):
        return self.config.physics

    @property
    def d(self):
        return self.config.decision

    @property
    def current_wind(self) -> np.ndarray:
        return self.instance.wind_at(self.time)

    @property
    def reserve_energy(self) -> float:
        """式 (1.8) 的服务升级和最多一格被动悬停安全余量。"""
        return self.p.hover_power * (
            (self.p.emergency_service_time - self.p.normal_service_time) + self.instance.delta_t
        )


    # 这个模块应该是一个针对实际具体场景的资源节省策略，因为实际环境中，都是固定的。
    def reset(self) -> Observation:
        self.time = 0.0
        self.grid_index = 0
        self.route_history = []
        self.total_travel_time = 0.0
        self.total_active_field_wait_time = 0.0
        self.decision_count = 0
        self.joint_decision_count = 0
        self.joint_size_sum = 0
        self.episode_reward = 0.0
        self.truncated = False
        self.turbines = [
            _Turbine(position=pos.copy(), alert_time=float(alert))
            for pos, alert in zip(self.instance.turbine_positions, self.instance.alert_times)
        ]
        self.uavs = [
            _Uav(position=self.instance.nest_position.copy(), battery=self.p.battery_capacity)
            for _ in range(self.instance.num_uavs)
        ]
        # 按事件次序，t=0 的告警必须先于初始网格决策生效。
        self._process_events_at(0.0)
        self._last_observation = self.observe()
        return self._last_observation

    # ------------------------------------------------------------------
    # 连续时间事件推进, 获取对应状态的功率
    # ------------------------------------------------------------------
    def _energy_rate(self, uav: _Uav) -> float:
        if uav.committed: # 无人机正在执行已分配的动作
            if uav.mode == UavMode.FLY:
                return self.p.flight_power
            if uav.mode == UavMode.SERVE:
                return self.p.hover_power
            if uav.mode == UavMode.WAIT and not self._at_nest(uav.position):
                return self.p.hover_power
            return 0.0  # 机巢 WAIT 和 CHARGE 不消耗任务电量
        # 承诺在两个网格之间结束后，场外 UAV 原地被动悬停至下一网格。(处理额外的被动等待时间)
        return 0.0 if self._at_nest(uav.position) else self.p.hover_power

    def _advance_energy(self, duration: float) -> None:
        if duration <= 0:
            return
        for uav in self.uavs:
            uav.battery -= self._energy_rate(uav) * duration
            if uav.battery < -1.0e-4:
                raise RuntimeError("电量降为负数：动作掩码或连续能耗更新存在错误。")
            uav.battery = max(0.0, uav.battery)

    def _next_event_time(self, target: float) -> float:
        candidates = [target]
        for turbine in self.turbines:
            if not turbine.alert_processed and turbine.alert_time <= target + EPS:
                candidates.append(turbine.alert_time)
        for uav in self.uavs:
            if not uav.committed:
                continue
            if uav.mode == UavMode.FLY and uav.arrival_time is not None:
                candidates.append(uav.arrival_time)
            elif uav.mode in (UavMode.SERVE, UavMode.CHARGE, UavMode.WAIT):
                candidates.append(uav.epsilon)
        # 过滤由于浮点误差落在当前时刻之前的候选。
        return min(max(self.time, value) for value in candidates if value <= target + EPS)

    def _advance_to(self, target: float) -> None:
        if target < self.time - EPS:
            raise ValueError("环境时间不能倒退。")
        while self.time < target - EPS:
            event_time = self._next_event_time(target)
            self._advance_energy(event_time - self.time)
            self.time = event_time
            self._process_events_at(event_time)
            if event_time >= target - EPS:
                break
        if self.time < target:
            self._advance_energy(target - self.time)
            self.time = target
        self._process_events_at(target)

    def _process_events_at(self, event_time: float) -> None:
        """严格按“告警→到达→完成”的顺序处理同一时刻事件。"""
        # 1) 告警更新(主要是更新风机状态)。服务恰好开始时属于 R1，恰好常规结束时属于 R2。
        for idx, turbine in enumerate(self.turbines):
            if not turbine.alert_processed and turbine.alert_time <= event_time + EPS:
                self._handle_alert(idx, event_time)

        # 2) 飞行到达并立即开始服务或充电。
        for uav_id, uav in enumerate(self.uavs):
            if (
                uav.committed
                and uav.mode == UavMode.FLY
                and uav.arrival_time is not None
                and uav.arrival_time <= event_time + EPS
            ):
                self._handle_arrival(uav_id, event_time)

        # 3) 服务、充电、主动等待完成。告警可能已经延长了 service_end/epsilon。
        for uav_id, uav in enumerate(self.uavs):
            if not uav.committed or uav.epsilon > event_time + EPS:
                continue
            if uav.mode == UavMode.SERVE:
                self._handle_service_completion(uav_id, event_time)
            elif uav.mode == UavMode.CHARGE:
                uav.battery = self.p.battery_capacity
                uav.committed = False
            elif uav.mode == UavMode.WAIT:
                uav.committed = False

    # 一台风机告警了，根据它"现在处于什么阶段"（还没派 / 在途 / 正在服务 / 
    # 常规已完成），决定怎么升级任务、怎么延长 UAV 的承诺、怎么设截止
    def _handle_alert(self, turbine_id: int, event_time: float) -> None:
        turbine = self.turbines[turbine_id]
        turbine.alert_processed = True
        turbine.deadline = turbine.alert_time + self.p.emergency_window

        if not turbine.normal_completed:
            if turbine.status == TurbineStatus.PENDING_NORMAL:
                # R1：尚未派遣，直接进入待紧急集合。
                turbine.status = TurbineStatus.PENDING_EMERGENCY
            elif turbine.status == TurbineStatus.LOCKED and turbine.visit_kind == "normal":
                # R1：UAV 已在途中。保持锁定和航线，只把到达后的服务升级。
                assigned_id = turbine.assigned_uav
                if assigned_id is None:
                    raise RuntimeError("锁定的风机缺少已分配的 UAV。")
                assigned = self.uavs[assigned_id]
                arrival_time = assigned.arrival_time
                if arrival_time is None:
                    raise RuntimeError("前往锁定风机的 UAV 缺少到达时刻。")
                turbine.visit_kind = "emergency"
                assigned.epsilon = arrival_time + self.p.emergency_service_time
            elif turbine.status == TurbineStatus.SERVICING and turbine.visit_kind == "normal":
                # R2：常规服务不中断，总结束时刻改为 sigma_N + s_E。
                assigned_id = turbine.assigned_uav
                normal_start = turbine.normal_service_start
                if assigned_id is None or normal_start is None:
                    raise RuntimeError("正在常规服务的风机缺少 UAV 或服务开始时刻。")
                service_end = normal_start + self.p.emergency_service_time
                turbine.visit_kind = "emergency"
                turbine.alert_response_start = normal_start
                turbine.service_end = service_end
                self.uavs[assigned_id].epsilon = service_end
        else:
            # R3：常规访问已经完成，告警创建一次新的紧急访问。
            turbine.status = TurbineStatus.PENDING_EMERGENCY
            turbine.visit_kind = None
            turbine.service_start = None
            turbine.service_end = None
            turbine.assigned_uav = None

    def _handle_arrival(self, uav_id: int, event_time: float) -> None:
        uav = self.uavs[uav_id]
        uav.position = np.asarray(uav.flight_destination, dtype=np.float64).copy()
        if uav.returning_to_nest:
            uav.mode = UavMode.CHARGE
            uav.returning_to_nest = False
            uav.arrival_time = None
            uav.epsilon = event_time + self.p.charge_time
            return

        turbine_id = uav.target_turbine
        if turbine_id is None:
            raise RuntimeError("飞行到达事件缺少目标风机。")
        turbine = self.turbines[turbine_id]
        turbine.status = TurbineStatus.SERVICING
        turbine.service_start = event_time
        if not turbine.normal_completed and turbine.normal_service_start is None:
            turbine.normal_service_start = event_time
        if turbine.visit_kind == "emergency" and turbine.alert_response_start is None:
            turbine.alert_response_start = event_time
        duration = self._service_duration(turbine)
        turbine.service_end = event_time + duration
        uav.mode = UavMode.SERVE
        uav.arrival_time = None
        uav.service_turbine = turbine_id
        uav.epsilon = turbine.service_end

    def _handle_service_completion(self, uav_id: int, event_time: float) -> None:
        uav = self.uavs[uav_id]
        turbine_id = uav.service_turbine
        if turbine_id is None:
            raise RuntimeError("SERVE 完成事件缺少服务风机。")
        turbine = self.turbines[turbine_id]
        turbine.normal_completed = True
        if turbine.visit_kind == "emergency":
            turbine.alert_handled = True
        turbine.status = TurbineStatus.COMPLETED
        turbine.assigned_uav = None
        turbine.visit_kind = None
        turbine.service_end = event_time
        uav.committed = False
        uav.service_turbine = None
        uav.target_turbine = None
        uav.epsilon = event_time

    # ------------------------------------------------------------------
    # 观测与可行性
    # ------------------------------------------------------------------
    def _at_nest(self, position: np.ndarray) -> bool:
        return bool(np.linalg.norm(position - self.instance.nest_position) <= 1.0e-7)

    def _service_duration(self, turbine: _Turbine) -> float:
        return (
            self.p.emergency_service_time
            if turbine.visit_kind == "emergency" or turbine.status == TurbineStatus.PENDING_EMERGENCY
            else self.p.normal_service_time
        )

    def _decision_order(self) -> List[int]:
        # 已完成状态在剩余网格中保持为吸收状态：所有 UAV 都执行 NO_ACTION。
        if self._terminal():
            return []
        ready = [idx for idx, uav in enumerate(self.uavs) if not uav.committed and uav.epsilon <= self.time + EPS]
        return sorted(ready, key=lambda idx: (self.uavs[idx].epsilon, idx))

    def _required_energy(self, uav: _Uav, turbine: _Turbine) -> float:
        outbound = travel_time(uav.position, turbine.position, self.current_wind, self.p.air_speed)
        return_time = worst_case_travel_time(
            turbine.position,
            self.instance.nest_position,
            self.p.air_speed,
            self.p.max_wind_speed,
        )
        service = (
            self.p.emergency_service_time
            if turbine.status == TurbineStatus.PENDING_EMERGENCY
            else self.p.normal_service_time
        )
        return self.p.flight_power * (outbound + return_time) + self.p.hover_power * service + self.reserve_energy

    def _future_uav_state(self, uav: _Uav) -> Tuple[np.ndarray, float, float]:
        """返回 UAV token 的“空闲时位置、距离空闲时间、空闲时电量”。"""
        if not uav.committed:
            return uav.position.copy(), 0.0, uav.battery
        remaining = max(0.0, uav.epsilon - self.time)
        if uav.mode == UavMode.FLY:
            if uav.returning_to_nest:
                return self.instance.nest_position.copy(), remaining, self.p.battery_capacity
            target = uav.target_turbine
            arrival_time = uav.arrival_time
            if target is None or arrival_time is None:
                raise RuntimeError("飞行中的巡检 UAV 缺少目标风机或到达时刻。")
            turbine = self.turbines[target]
            remaining_flight = max(0.0, arrival_time - self.time)
            remaining_service = self._service_duration(turbine)
            battery = uav.battery - self.p.flight_power * remaining_flight - self.p.hover_power * remaining_service
            return turbine.position.copy(), remaining, max(0.0, battery)
        if uav.mode == UavMode.SERVE:
            battery = uav.battery - self.p.hover_power * remaining
            return uav.position.copy(), remaining, max(0.0, battery)
        if uav.mode == UavMode.WAIT:
            rate = 0.0 if self._at_nest(uav.position) else self.p.hover_power
            return uav.position.copy(), remaining, max(0.0, uav.battery - rate * remaining)
        # CHARGE 完成时的位置为机巢，电量为 B。
        return self.instance.nest_position.copy(), remaining, self.p.battery_capacity

    def observe(self) -> Observation:
        n, m = self.instance.num_turbines, self.instance.num_uavs
        radius = max(float(np.linalg.norm(self.instance.turbine_positions, axis=1).max()), 1.0)
        turbine_features = np.zeros((n, 8), dtype=np.float32)
        for idx, turbine in enumerate(self.turbines):
            turbine_features[idx, :2] = (turbine.position - self.instance.nest_position) / radius
            turbine_features[idx, 2 + int(turbine.status)] = 1.0
            if turbine.status == TurbineStatus.PENDING_EMERGENCY:
                raw_window = (turbine.deadline - self.time) / self.p.emergency_window
                turbine_features[idx, 7] = np.clip(raw_window, -2.0, 1.0)
            else:
                turbine_features[idx, 7] = 1.0

        ready_order = self._decision_order()
        ready_set = set(ready_order)
        # 与 MAPT 的固定车辆维度一致：真实决策者排在前面，忙碌 UAV 作为
        # NO_ACTION padding 排在后面。这样真实动作的自回归链不会被 padding 打断。
        order = ready_order + [idx for idx in range(m) if idx not in ready_set]
        decision_mask = np.zeros(m, dtype=bool)
        decision_mask[: len(ready_order)] = True
        uav_features = np.zeros((m, 5), dtype=np.float32)
        for idx, uav in enumerate(self.uavs):
            idle_position, remaining, idle_battery = self._future_uav_state(uav)
            uav_features[idx, :2] = (idle_position - self.instance.nest_position) / radius
            uav_features[idx, 2] = remaining / self.instance.tau_bar
            uav_features[idx, 3] = idle_battery / self.p.battery_capacity
            uav_features[idx, 4] = float(idx in ready_set)

        status_counts = np.zeros(3, dtype=np.float32)
        status_counts[0] = sum(t.status == TurbineStatus.PENDING_NORMAL for t in self.turbines) / n
        status_counts[1] = sum(t.status == TurbineStatus.PENDING_EMERGENCY for t in self.turbines) / n
        status_counts[2] = sum(t.status in (TurbineStatus.LOCKED, TurbineStatus.SERVICING) for t in self.turbines) / n
        global_features = np.concatenate(
            [
                np.array([self.time / max(self.instance.time_horizon, EPS)], dtype=np.float32),
                (self.current_wind / self.p.air_speed).astype(np.float32),
                status_counts,
            ]
        ).astype(np.float32)

        e_mask = np.zeros((m, n), dtype=bool)
        n_mask = np.zeros((m, n + 1), dtype=bool)
        w_mask = np.zeros((m, len(self.d.wait_slots)), dtype=bool)
        for row, uav_id in enumerate(ready_order):
            uav = self.uavs[uav_id]
            for idx, turbine in enumerate(self.turbines):
                enough = uav.battery + EPS >= self._required_energy(uav, turbine)
                e_mask[row, idx] = turbine.status == TurbineStatus.PENDING_EMERGENCY and enough
                n_mask[row, idx] = turbine.status == TurbineStatus.PENDING_NORMAL and enough
            if not self._at_nest(uav.position):
                return_energy = self.p.flight_power * worst_case_travel_time(
                    uav.position,
                    self.instance.nest_position,
                    self.p.air_speed,
                    self.p.max_wind_speed,
                )
                n_mask[row, n] = uav.battery + EPS >= return_energy
            for wait_idx, slots in enumerate(self.d.wait_slots):
                if self._at_nest(uav.position):
                    w_mask[row, wait_idx] = True
                else:
                    return_energy = self.p.flight_power * worst_case_travel_time(
                        uav.position,
                        self.instance.nest_position,
                        self.p.air_speed,
                        self.p.max_wind_speed,
                    )
                    required = self.p.hover_power * slots * self.instance.delta_t + return_energy + self.reserve_energy
                    w_mask[row, wait_idx] = uav.battery + EPS >= required
            # 此处只记录等待档位的物理可行性。告警期后的 W 屏蔽必须在
            # 自回归解码的每一步重新判断：前序 UAV 可能刚好锁定最后一个目标。

        return Observation(
            turbine_features=turbine_features,
            uav_features=uav_features,
            global_features=global_features,
            decision_order=np.asarray(order, dtype=np.int64),
            decision_mask=decision_mask,
            e_mask=e_mask,
            n_mask=n_mask,
            w_mask=w_mask,
            locked_mask=np.asarray([t.status == TurbineStatus.LOCKED for t in self.turbines], dtype=bool),
            wait_slots=np.asarray(self.d.wait_slots, dtype=np.int64),
            delta_t=self.instance.delta_t,
            tau_bar=self.instance.tau_bar,
            time=self.time,
            alert_horizon=self.instance.alert_horizon,
        )

    # ------------------------------------------------------------------
    # 联合动作、奖励与终止
    # ------------------------------------------------------------------
    def _validate_and_dispatch(
        self, observation: Observation, actions: Sequence[Action]
    ) -> Tuple[float, float]:
        """校验并派发联合动作，返回新增飞行与场外主动等待时间。

        等待时间在 W 动作发出时一次性计入，与飞行航段在出发时一次性
        计入的方式一致，因此后续网格不会重复计算同一段等待。
        """
        if len(actions) != len(observation.decision_order):
            raise ValueError("联合动作必须为每架 UAV 提供一项；忙碌 UAV 使用 NO_ACTION。")
        temporary_locked = observation.locked_mask.copy()
        travel_sum = 0.0
        active_field_wait_sum = 0.0
        for row, (expected_uav, action) in enumerate(zip(observation.decision_order, actions)):
            if action.uav_id != int(expected_uav):
                raise ValueError("动作顺序必须与 observation.decision_order 完全一致。")
            can_decide = bool(observation.decision_mask[row])
            if not can_decide:
                if action.category != ActionCategory.NO_ACTION or action.parameter != -1:
                    raise ValueError(f"忙碌 UAV {action.uav_id} 必须执行 NO_ACTION。")
                continue
            if action.category == ActionCategory.NO_ACTION:
                raise ValueError(f"可决策 UAV {action.uav_id} 不能主动选择 NO_ACTION。")
            uav = self.uavs[action.uav_id]
            if action.category == ActionCategory.E:
                target = action.parameter
                legal = 0 <= target < len(self.turbines) and observation.e_mask[row, target] and not temporary_locked[target]
                if not legal:
                    raise ValueError(f"UAV {action.uav_id} 的 E 动作不合法: {target}")
                travel_sum += self._dispatch_to_turbine(action.uav_id, target, ActionCategory.E)
                temporary_locked[target] = True
            elif action.category == ActionCategory.N:
                target = action.parameter
                if target == -1:
                    if not observation.n_mask[row, -1]:
                        raise ValueError(f"UAV {action.uav_id} 当前不能返航。")
                    travel_sum += self._dispatch_to_nest(action.uav_id)
                else:
                    legal = 0 <= target < len(self.turbines) and observation.n_mask[row, target] and not temporary_locked[target]
                    if not legal:
                        raise ValueError(f"UAV {action.uav_id} 的 N 风机动作不合法: {target}")
                    travel_sum += self._dispatch_to_turbine(action.uav_id, target, ActionCategory.N)
                    temporary_locked[target] = True
            elif action.category == ActionCategory.W:
                indices = np.flatnonzero(observation.wait_slots == action.parameter)
                if len(indices) != 1 or not observation.w_mask[row, indices[0]]:
                    raise ValueError(f"UAV {action.uav_id} 的等待档位不合法: {action.parameter}")
                # 与策略解码使用相同的临时锁定集合，防止告警期结束后
                # 仍有可选任务或返航节点时选择 W。
                e_available = np.any(observation.e_mask[row] & ~temporary_locked)
                n_available = np.any(observation.n_mask[row, :-1] & ~temporary_locked) or bool(observation.n_mask[row, -1])
                if observation.time >= observation.alert_horizon - EPS and (e_available or n_available):
                    raise ValueError(f"UAV {action.uav_id} 在告警期结束后还有可行目标，不能等待。")

                # action.parameter 是等待槽数，实际时长为 r * delta_t。
                # 只有场外 W 才意味着耗能的主动悬停；机巢 W 不计成本。
                if not self._at_nest(uav.position):
                    active_field_wait_sum += action.parameter * self.instance.delta_t
                self._dispatch_wait(action.uav_id, action.parameter)
            else:  # 防止未来扩展枚举时静默落入 W 分支。
                raise ValueError(f"未知动作类别: {action.category}")
        self._process_events_at(self.time)  # 处理同位置目标产生的零旅行时间到达
        self.total_active_field_wait_time += active_field_wait_sum
        return travel_sum, active_field_wait_sum

    def _dispatch_to_turbine(self, uav_id: int, turbine_id: int, category: ActionCategory) -> float:
        uav, turbine = self.uavs[uav_id], self.turbines[turbine_id]
        duration = travel_time(uav.position, turbine.position, self.current_wind, self.p.air_speed)
        origin = uav.position.copy()
        arrival = self.time + duration
        turbine.status = TurbineStatus.LOCKED
        turbine.assigned_uav = uav_id
        turbine.visit_kind = "emergency" if category == ActionCategory.E else "normal"
        uav.mode = UavMode.FLY
        uav.committed = True
        uav.target_turbine = turbine_id
        uav.returning_to_nest = False
        uav.arrival_time = arrival
        uav.flight_origin = origin
        uav.flight_destination = turbine.position.copy()
        uav.epsilon = arrival + self._service_duration(turbine)
        self.route_history.append(
            RouteSegment(uav_id, origin, turbine.position.copy(), self.time, arrival, category, turbine_id)
        )
        self.total_travel_time += duration
        return duration

    def _dispatch_to_nest(self, uav_id: int) -> float:
        uav = self.uavs[uav_id]
        duration = travel_time(uav.position, self.instance.nest_position, self.current_wind, self.p.air_speed)
        origin = uav.position.copy()
        arrival = self.time + duration
        uav.mode = UavMode.FLY
        uav.committed = True
        uav.target_turbine = None
        uav.returning_to_nest = True
        uav.arrival_time = arrival
        uav.flight_origin = origin
        uav.flight_destination = self.instance.nest_position.copy()
        uav.epsilon = arrival + self.p.charge_time
        self.route_history.append(
            RouteSegment(uav_id, origin, self.instance.nest_position.copy(), self.time, arrival, ActionCategory.N, None)
        )
        self.total_travel_time += duration
        return duration

    def _dispatch_wait(self, uav_id: int, slots: int) -> None:
        uav = self.uavs[uav_id]
        uav.mode = UavMode.WAIT
        uav.committed = True
        uav.epsilon = self.time + slots * self.instance.delta_t
        uav.target_turbine = None
        uav.returning_to_nest = False
        uav.arrival_time = None

    def _lateness_at(self, time: float) -> float:
        total = 0.0
        for turbine in self.turbines:
            if not turbine.alert_processed or turbine.alert_time > time + EPS:
                continue
            response = turbine.alert_response_start
            endpoint = time if response is None else min(time, response)
            total += max(0.0, endpoint - turbine.deadline)
        return total

    def _normal_delay_at(self, time: float) -> float:
        """返回截至 ``time`` 的常规任务累计等待量（单位：风机·秒）。

        每台风机的常规任务都在回合开始时释放。它的等待计时在以下两个
        事件中较早发生的一个时刻停止：

        1. UAV 到达并首次开始服务该风机；
        2. 风机产生告警，原常规任务转为紧急任务。

        因此，正在飞往常规风机的航段仍会累计正常的响应等待；告警发生后
        则由紧急迟到项接管，不再继续累计常规等待。这里直接使用连续事件
        时刻，所以服务或告警发生在网格内部时只累计到真实事件时刻。

        ``alert_time`` 虽然在实例生成时已经采样，但取 ``min(time, ...)``
        保证未来告警不会影响当前数值，也不会向策略观测泄漏未来信息。
        """
        total = 0.0
        for turbine in self.turbines:
            service_start = (
                math.inf
                if turbine.normal_service_start is None
                else turbine.normal_service_start
            )
            stop_time = min(time, turbine.alert_time, service_start)
            total += max(0.0, stop_time)
        return total

    def unfinished_task_count(self) -> int:
        """统计当前尚未全部完成的风机，用于截断惩罚和评估。"""
        return sum(t.status != TurbineStatus.COMPLETED for t in self.turbines)

    def _terminal(self) -> bool:
        if self.time < self.instance.alert_horizon - EPS:
            return False
        if any(t.status != TurbineStatus.COMPLETED for t in self.turbines):
            return False
        if any(u.committed and u.mode in (UavMode.FLY, UavMode.SERVE) for u in self.uavs):
            return False
        return all(self._at_nest(u.position) for u in self.uavs)

    def _advance_one_grid(self) -> Tuple[bool, bool]:
        """严格推进一个网格，并只在第 ``N_max`` 格结束回合。

        这对应 MAPT 的 ``frame += 1``：即使全部 UAV 都忙碌，本次 step 仍然
        产生一个固定时间片。若任务提前完成，环境在余下网格保持吸收状态。
        """
        if self.grid_index >= self.instance.max_grid:
            raise RuntimeError("回合已经结束，不能继续调用 step。")
        self.grid_index += 1
        self._advance_to(self.grid_index * self.instance.delta_t)
        if self.grid_index < self.instance.max_grid:
            return False, False
        terminated = self._terminal()
        self.truncated = not terminated
        return terminated, self.truncated

    def step(self, actions: Sequence[Action]) -> Tuple[Optional[Observation], float, bool, Dict[str, float | bool]]:
        observation = self._last_observation if self._last_observation is not None else self.observe()
        old_lateness = self._lateness_at(self.time)
        old_normal_delay = self._normal_delay_at(self.time)
        travel_increment, active_field_wait_increment = self._validate_and_dispatch(observation, actions)
        active_count = int(observation.decision_mask.sum())
        if active_count > 0:
            self.decision_count += 1
        if active_count > 1:
            self.joint_decision_count += 1
            self.joint_size_sum += active_count

        terminated, truncated = self._advance_one_grid()
        new_lateness = self._lateness_at(self.time)
        new_normal_delay = self._normal_delay_at(self.time)
        lateness_increment = new_lateness - old_lateness
        normal_delay_increment = new_normal_delay - old_normal_delay
        reward = -(
            travel_increment
            + self.d.lateness_weight * lateness_increment
            + self.d.normal_delay_weight * normal_delay_increment
            + self.d.field_wait_weight * active_field_wait_increment
        ) / self.instance.tau_bar
        if truncated:
            max_one_way = max(
                worst_case_travel_time(
                    self.instance.nest_position,
                    point,
                    self.p.air_speed,
                    self.p.max_wind_speed,
                )
                for point in self.instance.turbine_positions
            )
            terminal_penalty = 2.0 * max_one_way / self.instance.tau_bar
            reward -= terminal_penalty * self.unfinished_task_count()
        self.episode_reward += reward
        done = terminated or truncated
        self._last_observation = None if done else self.observe()
        info: Dict[str, float | bool] = {
            "terminated": terminated,
            "truncated": truncated,
            "travel_increment": travel_increment,
            "active_field_wait_increment": active_field_wait_increment,
            "lateness_increment": lateness_increment,
            "normal_delay_increment": normal_delay_increment,
            "time": self.time,
        }
        return self._last_observation, reward, done, info

    def metrics(self) -> Dict[str, float | bool]:
        lateness = self._lateness_at(self.time)
        normal_delay = self._normal_delay_at(self.time)
        objective = (
            self.total_travel_time
            + self.d.lateness_weight * lateness
            + self.d.normal_delay_weight * normal_delay
            + self.d.field_wait_weight * self.total_active_field_wait_time
        )
        return {
            # rollout_steps 对固定网格训练应恒等于 N_max；decisions 只统计
            # 至少有一架 UAV 产生真实 E/N/W 动作的网格，二者不要混淆。
            "rollout_steps": float(self.grid_index),
            "total_travel_time": self.total_travel_time,
            "total_active_field_wait_time": self.total_active_field_wait_time,
            "total_lateness": lateness,
            "total_normal_delay": normal_delay,
            "objective": objective,
            "reward": self.episode_reward,
            "decisions": float(self.decision_count),
            "truncated": self.truncated,
            "completed": self._terminal(),
            "joint_decision_rate": self.joint_decision_count / max(self.decision_count, 1),
            "mean_joint_size": self.joint_size_sum / max(self.joint_decision_count, 1),
        }

