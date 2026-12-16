"""Chen 等 (2026, §5.3) 的滚动算法及风场巡检中的紧急优先变体。

每次只使用当前网格的风、已经发布的任务和 UAV 状态。滚动计划只派发
每条航线的第一步，后续航段在下一次可决策时按新观测重新规划。
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import cache
from itertools import combinations

import numpy as np

from dynamic_uav.envs import WindFarmEnv
from dynamic_uav.envs.physics import EPS, travel_time, worst_case_travel_time
from dynamic_uav.types import Action, ActionCategory, Observation, TurbineStatus


def _dispatch(
    env: WindFarmEnv,
    observation: Observation,
    planned_heads: dict[int, int],
    *,
    emergency_first: bool = False,
) -> list[Action]:
    """按环境规定的顺序派发，并同步更新网格内的临时风机锁。"""
    actions = []
    locked = observation.locked_mask.copy()
    wind = env.current_wind
    for row, uid in enumerate(observation.decision_order):
        uav_id = int(uid)
        if not observation.decision_mask[row]:
            actions.append(Action(uav_id, ActionCategory.NO_ACTION, -1))
            continue

        emergency = observation.e_mask[row]
        legal = (emergency | observation.n_mask[row, :-1]) & ~locked
        target = planned_heads.get(row)
        if target is None or not legal[target]:
            # 先为仍能执行原计划的后序 UAV 保留首站；必要时使用全部可行目标，
            # 避免因预测路线占位而拒绝环境允许的动作。
            candidates = np.flatnonzero(legal).tolist()
            unreserved = [i for i in candidates if i not in planned_heads.values()]
            origin = env.uavs[uav_id].position
            # 紧急优先变体先比较任务级别，再比较飞行时间。legal 已排除
            # 电量不足和被前序 UAV 选走的风机，紧急候选为空时自然比较常规任务。
            target = min(
                unreserved or candidates,
                key=lambda i: (
                    emergency_first and not emergency[i],
                    travel_time(origin, env.turbines[i].position, wind, env.p.air_speed),
                ),
                default=None,
            )
        if target is not None:
            category = ActionCategory.E if emergency[target] else ActionCategory.N
            actions.append(Action(uav_id, category, target))
            locked[target] = True
        elif observation.n_mask[row, -1]:
            actions.append(Action(uav_id, ActionCategory.N, -1))
        else:
            # 没有风机或返航动作时可以等待，告警期结束后也满足环境的等待限制。
            slots = int(observation.wait_slots[observation.w_mask[row]].min())
            actions.append(Action(uav_id, ActionCategory.W, slots))
    return actions


def rolling_greedy(env: WindFarmEnv, observation: Observation) -> list[Action]:
    """在 E/N 可行风机中选择当前风下飞行时间最短的一台。"""
    return _dispatch(env, observation, {})


def rolling_greedy_emergency_first(env: WindFarmEnv, observation: Observation) -> list[Action]:
    """先就近选择可行紧急风机，紧急候选为空时就近选择可行常规风机。"""
    return _dispatch(env, observation, {}, emergency_first=True)


def rolling_opt(env: WindFarmEnv, observation: Observation) -> list[Action]:
    """对可决策 UAV 执行最小增量插入，再用 Or-opt 交换连续访问片段。"""
    active_rows = np.flatnonzero(observation.decision_mask).tolist()
    if not active_rows:
        return _dispatch(env, observation, {})

    first_legal = (observation.e_mask | observation.n_mask[:, :-1]) & ~observation.locked_mask
    pending = np.flatnonzero(first_legal[active_rows].any(axis=0)).tolist()
    # 本轮只规划能被至少一架可用 UAV 立即选择的任务。闭合航线的中间航段
    # 以当前风估算时长，并逐站预留最坏逆风返航能量。
    nest = len(env.turbines)
    positions = [turbine.position for turbine in env.turbines] + [env.instance.nest_position]
    starts = {}
    batteries = {}
    for row in active_rows:
        uav = env.uavs[int(observation.decision_order[row])]
        starts[row] = len(positions)
        positions.append(uav.position)
        batteries[row] = uav.battery

    physics = env.p
    decision = env.d
    wind = env.current_wind
    now = observation.time
    deadlines = {
        i: env.turbines[i].deadline
        for i in pending
        if env.turbines[i].status == TurbineStatus.PENDING_EMERGENCY
    }
    reserve = env.reserve_energy
    return_time = {
        i: worst_case_travel_time(positions[i], positions[nest], physics.air_speed, physics.max_wind_speed)
        for i in pending
    }

    @cache
    def leg(origin: int, destination: int) -> float:
        return travel_time(positions[origin], positions[destination], wind, physics.air_speed)

    @cache
    def cost(row: int, route: tuple[int, ...]) -> float:
        """估计从当前状态执行整条闭合路线的成本，物理不可行时返回无穷。"""
        if not route:
            return leg(starts[row], nest)
        if not first_legal[row, route[0]]:
            return math.inf

        time = now
        energy = batteries[row]
        origin = starts[row]
        total = 0.0
        for target in route:
            flight = leg(origin, target)
            arrival = time + flight
            service = physics.normal_service_time
            response_cost = decision.normal_delay_weight * (arrival - now)
            if target in deadlines:
                service = physics.emergency_service_time
                response_cost = decision.lateness_weight * max(0.0, arrival - deadlines[target])
            energy -= physics.flight_power * flight + physics.hover_power * service
            if energy + EPS < physics.flight_power * return_time[target] + reserve:
                return math.inf

            end = arrival + service
            # 服务仍在连续时刻结束。只有下一次出发要等到网格点，场外被动
            # 悬停计入电量消耗，对应环境的能量推进规则。
            time = max(end, math.ceil((end - EPS) / observation.delta_t) * observation.delta_t)
            energy -= physics.hover_power * (time - end)
            total += flight + response_cost
            origin = target

        home = leg(origin, nest)
        if time + home > env.instance.time_horizon + EPS:
            return math.inf
        return total + home

    # 先插入已经告警的风机，并按截止时间排序。常规风机按最早可达的
    # 顺序尝试插入。每次选择所有 UAV、所有位置中预计目标值增量最小的插入。
    pending.sort(key=lambda i: (
        deadlines.get(i, math.inf),
        min(leg(starts[row], i) for row in active_rows if first_legal[row, i]),
        i,
    ))
    routes: dict[int, tuple[int, ...]] = {row: () for row in active_rows}
    for target in pending:
        best_row = None
        best_route = ()
        best_delta = math.inf
        for row, route in routes.items():
            current_cost = cost(row, route)
            for index in range(len(route) + 1):
                candidate = route[:index] + (target,) + route[index:]
                delta = cost(row, candidate) - current_cost
                if delta < best_delta:
                    best_row, best_route, best_delta = row, candidate, delta
        if best_row is not None:
            routes[best_row] = best_route

    # 每个网格至多接受两次改进，给在线重规划设置固定的搜索深度。
    for _ in range(2):
        if not _improve_routes(routes, cost):
            break

    return _dispatch(env, observation, {row: route[0] for row, route in routes.items() if route})


def _improve_routes(
    routes: dict[int, tuple[int, ...]],
    cost: Callable[[int, tuple[int, ...]], float],
) -> bool:
    """对长度 1–3 的连续片段进行同路线和跨路线的首次改进搜索。"""
    for source, route in routes.items():
        source_cost = cost(source, route)
        for start, stop in combinations(range(len(route) + 1), 2):
            if stop - start > 3:
                continue
            segment = route[start:stop]
            reduced = route[:start] + route[stop:]
            for dest, dest_route in routes.items():
                if source == dest:
                    for index in range(len(reduced) + 1):
                        candidate = reduced[:index] + segment + reduced[index:]
                        if cost(source, candidate) < source_cost - EPS:
                            routes[source] = candidate
                            return True
                else:
                    reduced_cost = cost(source, reduced)
                    if not math.isfinite(reduced_cost):
                        continue
                    old_cost = source_cost + cost(dest, dest_route)
                    for index in range(len(dest_route) + 1):
                        candidate = dest_route[:index] + segment + dest_route[index:]
                        if reduced_cost + cost(dest, candidate) < old_cost - EPS:
                            routes[source] = reduced
                            routes[dest] = candidate
                            return True
    return False
