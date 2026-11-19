"""风场旅行时间和能量约束的纯函数实现。"""

from __future__ import annotations

import math

import numpy as np


EPS = 1.0e-9


def unit_direction(origin: np.ndarray, destination: np.ndarray) -> np.ndarray:
    """返回起点到终点的单位向量；同一点时返回零向量。"""
    delta = np.asarray(destination, dtype=np.float64) - np.asarray(origin, dtype=np.float64)
    distance = float(np.linalg.norm(delta))
    return np.zeros(2, dtype=np.float64) if distance <= EPS else delta / distance


def ground_speed(direction: np.ndarray, wind: np.ndarray, air_speed: float) -> float:
    """实现方法文档式 (1.6) 的沿航线对地速率。

    空速向量允许通过横向分量抵消侧风，剩余的纵向分量和顺/逆风分量
    共同形成沿目标方向的对地速度。
    """
    direction = np.asarray(direction, dtype=np.float64)
    wind = np.asarray(wind, dtype=np.float64)
    if float(np.linalg.norm(direction)) <= EPS:
        return math.inf
    projection = float(np.dot(wind, direction))
    radicand = projection * projection + air_speed * air_speed - float(np.dot(wind, wind))
    # 理论上 air_speed > ||wind|| 保证非负；max 防止浮点误差产生微小负数。
    return projection + math.sqrt(max(radicand, 0.0))


def travel_time(
    origin: np.ndarray,
    destination: np.ndarray,
    wind: np.ndarray,
    air_speed: float,
) -> float:
    """按出发时刻冻结的风计算一段飞行的确定旅行时间。"""
    distance = float(np.linalg.norm(np.asarray(destination) - np.asarray(origin)))
    if distance <= EPS:
        return 0.0
    speed = ground_speed(unit_direction(origin, destination), wind, air_speed)
    if speed <= EPS:
        raise ValueError("冻结风下的对地速度非正，请检查 air_speed 与风速上界。")
    return distance / speed


def worst_case_travel_time(
    origin: np.ndarray,
    destination: np.ndarray,
    air_speed: float,
    max_wind_speed: float,
) -> float:
    """式 (1.8) 使用的最坏逆风旅行时间。"""
    return float(np.linalg.norm(np.asarray(destination) - np.asarray(origin))) / (
        air_speed - max_wind_speed
    )


def clip_wind(wind: np.ndarray, max_wind_speed: float) -> np.ndarray:
    """把 OU 样本投影到闭球 ``||w|| <= w_max``。"""
    wind = np.asarray(wind, dtype=np.float64)
    norm = float(np.linalg.norm(wind))
    if norm <= max_wind_speed:
        return wind
    return wind * (max_wind_speed / norm)

