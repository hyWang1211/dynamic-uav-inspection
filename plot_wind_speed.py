"""生成一个风场实例，绘制任务时域内的风速曲线。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from dynamic_uav.config import load_config
from dynamic_uav.envs import generate_instance


def main() -> None:
    parser = argparse.ArgumentParser(description="生成一个随机风场实例并保存风速曲线。")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--seed", type=int, help="实例种子，默认使用配置中的 training.seed。")
    parser.add_argument("--output", type=Path, default=Path("output/wind_speed.png"))
    args = parser.parse_args()

    config = load_config(args.config)
    instance = generate_instance(config, seed=args.seed)

    # N 个决策间隔对应 N+1 个时刻，包含 t=0 和任务截止时刻。
    # wind_series 末尾额外生成的样本用于环境边界读取，绘图只取任务时域内的数据。
    time_minutes = np.arange(instance.max_grid + 1) * instance.delta_t / 60.0
    wind_vectors = instance.wind_series[: time_minutes.size]
    wind_speeds = np.linalg.norm(wind_vectors, axis=1)

    figure = Figure(figsize=(10, 4.5), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    # 将仿真采样点连成线，方便观察风速趋势。
    axis.plot(time_minutes, wind_speeds, color="#0369a1", linewidth=1.5, label="Simulated wind speed")
    if instance.forecast_wind_series is None:
        axis.axhline(
            float(np.linalg.norm(instance.expected_wind)),
            color="#64748b",
            linestyle="--",
            label="Reference wind speed",
        )
    else:
        forecast = np.linalg.norm(instance.forecast_wind_series[: time_minutes.size], axis=1)
        axis.plot(
            time_minutes, forecast, color="#64748b", linestyle="--", label="Forecast wind speed",
        )
    axis.axhline(
        config.physics.max_wind_speed,
        color="#b45309",
        linestyle=":",
        label="Wind speed limit",
    )
    axis.set(
        title=f"Wind speed over time (instance seed {instance.seed})",
        xlabel="Simulation time (min)",
        ylabel="Wind speed (m/s)",
        xlim=(0, instance.time_horizon / 60.0),
        ylim=(0, None),
    )
    axis.grid(alpha=0.25)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncols=3, frameon=False)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=180)
    print(f"已保存 {args.output}（种子 {instance.seed}，{time_minutes.size} 个采样点）")


if __name__ == "__main__":
    main()
