"""评估结果可视化。

除了回合结束后的总路径图，本模块还可以绘制某个决策网格的完整现场快照：
风机任务状态、UAV 的连续位置、历史/当前航迹、本步动作、风场和任务统计。
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

from dynamic_uav.envs.environment import WindFarmEnv
from dynamic_uav.types import Action, ActionCategory, Observation, TurbineStatus, UavMode


STATUS_STYLE = {
    TurbineStatus.PENDING_NORMAL: ("#94a3b8", "o", "Pending normal"),
    TurbineStatus.PENDING_EMERGENCY: ("#ef4444", "X", "Pending emergency"),
    TurbineStatus.LOCKED: ("#f59e0b", "o", "Assigned / locked"),
    TurbineStatus.SERVICING: ("#8b5cf6", "s", "Being serviced"),
    TurbineStatus.COMPLETED: ("#22c55e", "o", "Completed"),
}


def _xy(point: np.ndarray) -> tuple[float, float]:
    """将环境的二维坐标转换成 Matplotlib 注释接受的元组。"""
    return float(point[0]), float(point[1])


def uav_position_at(env: WindFarmEnv, uav_id: int, time: float | None = None) -> np.ndarray:
    """返回 UAV 在连续时间 ``time`` 的真实插值位置。

    环境只在到达事件发生时把 ``uav.position`` 改到终点，因此直接读取该字段会
    让飞行中的 UAV 在图上一直停在出发点。这里利用已记录航段的出发/到达时刻
    做线性插值，仅用于展示，不会改变环境状态或训练计算。
    """
    time = env.time if time is None else float(time)
    uav = env.uavs[uav_id]
    if not (uav.committed and uav.mode == UavMode.FLY):
        return uav.position.copy()

    for segment in reversed(env.route_history):
        if segment.uav_id != uav_id:
            continue
        if segment.departure - 1.0e-9 <= time <= segment.arrival + 1.0e-9:
            duration = max(segment.arrival - segment.departure, 1.0e-9)
            fraction = np.clip((time - segment.departure) / duration, 0.0, 1.0)
            return segment.start + fraction * (segment.end - segment.start)

    # 防御性回退：正常情况下活动航段一定已写入 route_history。
    return uav.position.copy()


def _action_text(action: Action, delta_t: float) -> str:
    """把分层动作转换为适合侧栏显示的紧凑文本。"""
    prefix = f"UAV {action.uav_id + 1}"
    if action.category == ActionCategory.E:
        return f"{prefix}: EMERGENCY -> T{action.parameter + 1:02d}"
    if action.category == ActionCategory.N and action.parameter >= 0:
        return f"{prefix}: NORMAL -> T{action.parameter + 1:02d}"
    if action.category == ActionCategory.N:
        return f"{prefix}: RETURN -> NEST"
    if action.category == ActionCategory.W:
        minutes = action.parameter * delta_t / 60.0
        return f"{prefix}: WAIT {action.parameter} slots ({minutes:.1f} min)"
    return f"{prefix}: NO ACTION (busy)"


def _uav_target_text(env: WindFarmEnv, uav_id: int) -> str:
    uav = env.uavs[uav_id]
    if not uav.committed:
        return "ready"
    if uav.mode == UavMode.FLY and uav.returning_to_nest:
        return "nest"
    if uav.target_turbine is not None:
        return f"T{uav.target_turbine + 1:02d}"
    if uav.service_turbine is not None:
        return f"T{uav.service_turbine + 1:02d}"
    if uav.mode == UavMode.CHARGE:
        return "charging"
    if uav.mode == UavMode.WAIT:
        return "waiting"
    return "-"


def plot_grid_snapshot(
    env: WindFarmEnv,
    observation: Observation,
    actions: Sequence[Action],
    output: str | Path,
    grid_step: int,
    dpi: int = 160,
) -> None:
    """绘制一个决策网格的现场状态和本步联合动作。

    图像对应动作发出前的时刻 ``t_n``。实线表示截至当前已经实际飞过的路径，
    活动航段的剩余部分使用点线，本步新决策使用更醒目的虚线箭头。
    """
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    time = float(observation.time)
    positions = env.instance.turbine_positions
    nest = env.instance.nest_position
    radius = max(
        env.config.instance.field_radius,
        float(np.max(np.abs(positions))) if positions.size else 1.0,
    ) * 1.12
    colors = plt.get_cmap("tab10")(np.linspace(0.0, 1.0, max(env.instance.num_uavs, 2)))

    figure = plt.figure(figsize=(14.5, 8.8), facecolor="#f4f7fb")
    layout = figure.add_gridspec(1, 2, width_ratios=(3.25, 1.25), wspace=0.06)
    axis = figure.add_subplot(layout[0, 0], facecolor="white")
    panel = figure.add_subplot(layout[0, 1], facecolor="#eef3f9")
    panel.axis("off")

    # 风场边界和机巢。
    axis.add_patch(
        Circle((nest[0], nest[1]), env.config.instance.field_radius, fill=False,
               edgecolor="#cbd5e1", linewidth=1.2, linestyle="--", zorder=0)
    )
    axis.scatter([nest[0]], [nest[1]], marker="*", s=300, c="#111827",
                 edgecolor="white", linewidth=1.2, zorder=8)
    axis.annotate("NEST", _xy(nest), xytext=(8, 8), textcoords="offset points",
                  fontsize=9, fontweight="bold", color="#111827")

    # 按任务状态分层绘制风机，并保留风机编号。
    for status, (color, marker, label) in STATUS_STYLE.items():
        indices = [idx for idx, turbine in enumerate(env.turbines) if turbine.status == status]
        if not indices:
            continue
        points = positions[indices]
        size = 95 if status == TurbineStatus.PENDING_EMERGENCY else 55
        axis.scatter(points[:, 0], points[:, 1], s=size, marker=marker, c=color,
                     edgecolor="white", linewidth=0.8, label=label, zorder=5)
    for idx, point in enumerate(positions):
        axis.annotate(f"T{idx + 1:02d}", _xy(point), xytext=(4, 4),
                      textcoords="offset points", fontsize=7, color="#334155", zorder=7)

    # 已完成航段为实线；正在飞行的航段拆成“已飞实线 + 剩余点线”。
    for segment in env.route_history:
        if segment.departure > time + 1.0e-9:
            continue
        color = colors[segment.uav_id]
        if segment.arrival <= time + 1.0e-9:
            axis.plot(
                [segment.start[0], segment.end[0]],
                [segment.start[1], segment.end[1]],
                color=color, linewidth=2.0, alpha=0.55, zorder=2,
            )
        else:
            duration = max(segment.arrival - segment.departure, 1.0e-9)
            fraction = np.clip((time - segment.departure) / duration, 0.0, 1.0)
            current = segment.start + fraction * (segment.end - segment.start)
            axis.plot([segment.start[0], current[0]], [segment.start[1], current[1]],
                      color=color, linewidth=2.8, alpha=0.85, zorder=3)
            axis.plot([current[0], segment.end[0]], [current[1], segment.end[1]],
                      color=color, linewidth=1.8, alpha=0.65, linestyle=":", zorder=2)

    current_positions = [uav_position_at(env, uav_id, time) for uav_id in range(len(env.uavs))]

    # 本步实际决策使用醒目虚线箭头。NO_ACTION 仅表示忙碌，不绘制箭头。
    for action in actions:
        if action.category == ActionCategory.NO_ACTION:
            continue
        start = current_positions[action.uav_id]
        destination = None
        if action.category in (ActionCategory.E, ActionCategory.N) and action.parameter >= 0:
            destination = positions[action.parameter]
        elif action.category == ActionCategory.N and action.parameter == -1:
            destination = nest
        if destination is not None:
            axis.annotate(
                "",
                xy=_xy(destination),
                xytext=_xy(start),
                arrowprops=dict(
                    arrowstyle="-|>", color=colors[action.uav_id], linewidth=2.6,
                    linestyle="--", mutation_scale=16, alpha=0.95,
                ),
                zorder=6,
            )
        elif action.category == ActionCategory.W:
            axis.scatter([start[0]], [start[1]], s=340, facecolors="none",
                         edgecolors=colors[action.uav_id], linewidths=2.0, zorder=7)

    # UAV 当前连续位置始终放在最上层。标记使用不同尺寸的空心菱形，因此多架
    # UAV 同处机巢或同一风机时会形成彩色同心轮廓，而不会被最后一架完全遮住。
    label_offsets = ((8, 8), (8, -17), (-27, 8), (-27, -17))
    for uav_id, point in enumerate(current_positions):
        marker_size = max(100, 235 - 35 * uav_id)
        axis.scatter([point[0]], [point[1]], s=marker_size, marker="D",
                     facecolors="white", edgecolors=[colors[uav_id]],
                     linewidth=2.3, zorder=10 + uav_id)
        offset = label_offsets[uav_id % len(label_offsets)]
        axis.annotate(
            f"U{uav_id + 1}", _xy(point), xytext=offset, textcoords="offset points",
            fontsize=9, fontweight="bold", color=colors[uav_id], zorder=15,
        )

    # 风向箭头只表达方向，长度在图上归一化；精确分量和速度写在侧栏。
    wind = env.current_wind
    wind_speed = float(np.linalg.norm(wind))
    if wind_speed > 1.0e-9:
        wind_unit = wind / wind_speed
        origin = np.array([-0.86 * radius, -0.86 * radius])
        axis.quiver(origin[0], origin[1], wind_unit[0], wind_unit[1],
                    angles="xy", scale_units="xy", scale=1.0 / (0.20 * radius),
                    width=0.006, color="#0284c7", zorder=9)
        axis.text(origin[0], origin[1] + 0.06 * radius, "WIND", fontsize=8,
                  color="#0369a1", fontweight="bold")

    axis.set_xlim(-radius, radius)
    axis.set_ylim(-radius, radius)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("East-West position x (m)", color="#475569")
    axis.set_ylabel("North-South position y (m)", color="#475569")
    axis.grid(color="#e2e8f0", linewidth=0.8, alpha=0.8)
    axis.tick_params(colors="#64748b")
    axis.set_title("Wind-farm operation map", loc="left", fontsize=15,
                   fontweight="bold", color="#0f172a", pad=12)

    status_counts = {
        status: sum(turbine.status == status for turbine in env.turbines)
        for status in TurbineStatus
    }
    wind_direction = (np.degrees(np.arctan2(wind[1], wind[0])) + 360.0) % 360.0
    total_grids = env.instance.max_grid
    elapsed_hours = time / 3600.0
    horizon_hours = env.instance.time_horizon / 3600.0

    panel.text(0.04, 0.965, f"GRID {grid_step + 1:03d} / {total_grids}",
               transform=panel.transAxes, fontsize=17, fontweight="bold", color="#0f172a")
    panel.text(0.04, 0.925,
               f"t = {time:,.0f} s  ({elapsed_hours:.2f} / {horizon_hours:.2f} h)",
               transform=panel.transAxes, fontsize=10, color="#475569")

    environment_text = (
        "ENVIRONMENT\n"
        f"Wind speed     {wind_speed:6.2f} m/s\n"
        f"Wind vector    ({wind[0]:+.2f}, {wind[1]:+.2f}) m/s\n"
        f"Direction      {wind_direction:6.1f} deg\n"
        f"Grid interval  {env.instance.delta_t:6.1f} s"
    )
    panel.text(0.04, 0.855, environment_text, transform=panel.transAxes,
               va="top", fontsize=9.4, family="monospace", linespacing=1.55,
               bbox=dict(boxstyle="round,pad=0.65", facecolor="white",
                         edgecolor="#cbd5e1", linewidth=1.0))

    task_text = (
        "TASK STATUS\n"
        f"Normal pending {status_counts[TurbineStatus.PENDING_NORMAL]:7d}\n"
        f"Emergency      {status_counts[TurbineStatus.PENDING_EMERGENCY]:7d}\n"
        f"Locked         {status_counts[TurbineStatus.LOCKED]:7d}\n"
        f"Servicing      {status_counts[TurbineStatus.SERVICING]:7d}\n"
        f"Completed      {status_counts[TurbineStatus.COMPLETED]:7d}\n"
        f"Lateness       {env._lateness_at(time):7.1f} s\n"
        f"Normal delay   {env._normal_delay_at(time):7.1f} turbine-s"
    )
    panel.text(0.04, 0.655, task_text, transform=panel.transAxes,
               va="top", fontsize=9.4, family="monospace", linespacing=1.45,
               bbox=dict(boxstyle="round,pad=0.65", facecolor="white",
                         edgecolor="#cbd5e1", linewidth=1.0))

    uav_lines = ["UAV STATUS"]
    for uav_id, uav in enumerate(env.uavs):
        mode = uav.mode.name if uav.committed else "READY"
        battery = 100.0 * uav.battery / env.p.battery_capacity
        uav_lines.append(
            f"U{uav_id + 1} {mode:<6} {battery:5.1f}%  -> {_uav_target_text(env, uav_id)}"
        )
    panel.text(0.04, 0.405, "\n".join(uav_lines), transform=panel.transAxes,
               va="top", fontsize=9.0, family="monospace", linespacing=1.5,
               bbox=dict(boxstyle="round,pad=0.65", facecolor="white",
                         edgecolor="#cbd5e1", linewidth=1.0))

    real_actions = [action for action in actions if action.category != ActionCategory.NO_ACTION]
    decision_lines = ["DECISION AT THIS GRID"]
    if real_actions:
        decision_lines.extend(_action_text(action, env.instance.delta_t) for action in real_actions)
    else:
        decision_lines.append("No new action (all UAVs busy / absorbed)")
    panel.text(0.04, 0.205, "\n".join(decision_lines), transform=panel.transAxes,
               va="top", fontsize=8.7, family="monospace", linespacing=1.45,
               bbox=dict(boxstyle="round,pad=0.65", facecolor="#e0f2fe",
                         edgecolor="#38bdf8", linewidth=1.1))

    # 自定义图例保持跨帧顺序固定，便于快速浏览或后续合成视频。
    legend_handles = [
        Line2D([0], [0], marker=style[1], color="none", markerfacecolor=style[0],
               markeredgecolor="white", markersize=8, label=style[2])
        for style in STATUS_STYLE.values()
    ]
    legend_handles.append(
        Line2D([0], [0], color="#475569", linewidth=2, label="Flown route"),
    )
    axis.legend(handles=legend_handles, loc="upper right", frameon=True, framealpha=0.94,
                facecolor="white", edgecolor="#e2e8f0", fontsize=8, ncol=2)

    replay_title = "UAV Dispatch Replay"
    if env.instance.seed is not None:
        replay_title += f"  |  instance seed {env.instance.seed}"
    figure.suptitle(
        replay_title,
        x=0.055, y=0.985, ha="left", fontsize=12, color="#475569",
    )
    figure.savefig(output, dpi=dpi, bbox_inches="tight", facecolor=figure.get_facecolor())
    plt.close(figure)


def plot_routes(env: WindFarmEnv, output: str | Path, title: str = "UAV routes") -> None:
    """每架 UAV 用一种颜色，箭头顺序就是连续环境中的真实出发顺序。"""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(9, 8))
    positions = env.instance.turbine_positions
    axis.scatter(positions[:, 0], positions[:, 1], s=28, c="tab:gray", label="Turbines", zorder=3)
    for idx, point in enumerate(positions):
        axis.annotate(str(idx + 1), _xy(point), xytext=(3, 3), textcoords="offset points", fontsize=7)
    nest = env.instance.nest_position
    axis.scatter([nest[0]], [nest[1]], marker="*", s=180, c="black", label="Nest", zorder=5)
    colors = plt.get_cmap("tab10")(np.linspace(0.0, 1.0, max(env.instance.num_uavs, 2)))
    used_labels: set[int] = set()
    for segment in env.route_history:
        delta = segment.end - segment.start
        label = f"UAV {segment.uav_id + 1}" if segment.uav_id not in used_labels else None
        used_labels.add(segment.uav_id)
        axis.arrow(
            segment.start[0],
            segment.start[1],
            delta[0],
            delta[1],
            width=max(env.config.instance.field_radius * 0.0012, 0.5),
            head_width=max(env.config.instance.field_radius * 0.018, 8.0),
            length_includes_head=True,
            color=colors[segment.uav_id],
            alpha=0.72,
            label=label,
            zorder=2,
        )
    metrics = env.metrics()
    axis.set_title(
        f"{title}\ntravel={metrics['total_travel_time']:.1f}, "
        f"field wait={metrics['total_active_field_wait_time']:.1f}, "
        f"normal delay={metrics['total_normal_delay']:.1f}, "
        f"lateness={metrics['total_lateness']:.1f}, objective={metrics['objective']:.1f}"
    )
    axis.set_xlabel("x (m)")
    axis.set_ylabel("y (m)")
    axis.set_aspect("equal", adjustable="box")
    axis.grid(alpha=0.2)
    axis.legend(loc="best", fontsize=8)
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)

