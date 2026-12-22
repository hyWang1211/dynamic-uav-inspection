"""用统一实例评估已训练模型或在线基线，输出逐回合指标和飞行路径图。"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Callable
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from tqdm import tqdm, trange

from dynamic_uav.baselines import BASELINES
from dynamic_uav.config import load_config
from dynamic_uav.envs import WindFarmEnv, generate_instance
from dynamic_uav.models import build_policy
from dynamic_uav.training import PPOTrainer
from dynamic_uav.types import Action, Observation
from dynamic_uav.utils.runtime import resolve_device, set_seed
from dynamic_uav.utils.visualization import plot_grid_snapshot, plot_routes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate and plot an online baseline or a policy checkpoint.")
    parser.add_argument("--config", default="configs/default.yaml")
    method = parser.add_mutually_exclusive_group(required=True)
    method.add_argument("--checkpoint")
    method.add_argument("--baseline", choices=tuple(BASELINES))
    parser.add_argument("--output", default="output/v3_eval")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--stochastic", action="store_true", help="Sample actions instead of greedy decoding.")
    parser.add_argument(
        "--snapshot-episode",
        type=int,
        default=None,
        help="Render all decision-grid snapshots for this zero-based evaluation episode.",
    )
    parser.add_argument(
        "--snapshot-dpi",
        type=int,
        default=160,
        help="DPI of per-grid snapshot PNG files (default: 160).",
    )
    return parser.parse_args()


@torch.inference_mode()
def evaluate_episode(
    select_actions: Callable[[WindFarmEnv, Observation], list[Action]],
    env: WindFarmEnv,
    snapshot_dir: Path | None,
    snapshot_dpi: int,
) -> dict[str, float | bool]:
    """让两类策略走相同的网格循环，可选地在动作发出前保存快照。"""
    observation = env.reset()
    grids = range(env.instance.max_grid)
    with tqdm(
        grids,
        desc="Rendering episode snapshots",
        leave=False,
        dynamic_ncols=True,
        disable=snapshot_dir is None,
    ) as progress:
        for grid_step in progress:
            actions = select_actions(env, observation)
            if snapshot_dir is not None:
                plot_grid_snapshot(
                    env,
                    observation,
                    actions,
                    snapshot_dir / f"frame_{grid_step:03d}_grid_{grid_step + 1:03d}.png",
                    grid_step=grid_step,
                    dpi=snapshot_dpi,
                )
            next_observation, _, done, _ = env.step(actions)
            if done:
                break
            if next_observation is None:
                raise RuntimeError("非终止网格缺少下一观测。")
            observation = next_observation
    if env.grid_index != env.instance.max_grid:
        raise RuntimeError("评估没有生成完整的固定网格回合。")
    metrics = env.metrics()
    metrics["unfinished_tasks"] = env.unfinished_task_count()
    # 常规延迟用于训练引导。评估另报扣除其加权贡献后的目标值，便于
    # 单独比较飞行、紧急超期与场外主动等待成本。
    metrics["objective_without_normal_delay"] = (
        metrics["objective"] - env.d.normal_delay_weight * metrics["total_normal_delay"]
    )
    # 还原成目标值的单位，以便在跨实例比较中计入与训练相同的未完成惩罚。
    metrics["penalized_objective"] = -env.episode_reward * env.instance.tau_bar
    alert_causes = env.instance.alert_causes
    if alert_causes is not None:
        # 到回合结束才汇总每台风机实际触发告警的原因。
        metrics["soft_alert_count"] = int((alert_causes == "soft").sum())
        metrics["hard_alert_count"] = int((alert_causes == "hard").sum())
    return metrics


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    evaluation_seed = cfg.training.seed + 1_000_000
    set_seed(evaluation_seed)
    instance_rng = (
        np.random.default_rng(evaluation_seed) if cfg.instance.rng_mode == "stream" else None
    )
    deterministic = bool(cfg.evaluation.deterministic and not args.stochastic)
    select_actions: Callable[[WindFarmEnv, Observation], list[Action]]
    if args.baseline is None:
        device = resolve_device(cfg.training.device)
        policy = build_policy(cfg).to(device)
        trainer = PPOTrainer(policy, cfg)
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
        trainer.load_state_dict(checkpoint["trainer"], load_optimizer=False)
        policy.eval()

        def select_policy_actions(_env: WindFarmEnv, observation: Observation) -> list[Action]:
            return policy.act(observation, deterministic=deterministic).actions

        select_actions = select_policy_actions
    else:
        select_actions = BASELINES[args.baseline]

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    episodes = cfg.evaluation.episodes if args.episodes is None else args.episodes
    if episodes <= 0:
        raise ValueError("评估回合数必须为正。")
    if args.snapshot_episode is not None and not 0 <= args.snapshot_episode < episodes:
        raise ValueError("--snapshot-episode 必须落在 [0, episodes) 范围内。")
    if args.snapshot_dpi <= 0:
        raise ValueError("--snapshot-dpi 必须为正。")
    rows = []
    for episode in trange(episodes, desc="Evaluation", dynamic_ncols=True):
        if instance_rng is None:
            seed = evaluation_seed + episode
            instance = generate_instance(cfg, seed=seed)
            seed_info = {"seed": seed}
        else:
            instance = generate_instance(cfg, rng=instance_rng)
            # 流种子与回合编号一起标识实例，可用于不同策略的配对比较。
            seed_info = {"stream_seed": evaluation_seed}
        env = WindFarmEnv(instance, cfg)
        snapshot_dir = output / f"episode_{episode:03d}_frames" if episode == args.snapshot_episode else None
        metrics = evaluate_episode(select_actions, env, snapshot_dir, args.snapshot_dpi)
        row = {"episode": episode, **seed_info, **metrics}
        rows.append(row)
        if episode < cfg.evaluation.plot_episodes:
            plot_routes(env, output / f"route_{episode:03d}.png", title=f"Episode {episode}")

    with (output / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        key: mean(float(row[key]) for row in rows)
        for key in (
            "total_travel_time",
            "total_active_field_wait_time",
            "total_lateness",
            "total_normal_delay",
            "objective",
            "objective_without_normal_delay",
            "penalized_objective",
            "reward",
            "unfinished_tasks",
            "joint_decision_rate",
        )
    }
    if cfg.blade_failure is not None:
        for key in ("soft_alert_count", "hard_alert_count"):
            summary[key] = mean(float(row[key]) for row in rows)
    summary["truncated_rate"] = mean(float(bool(row["truncated"])) for row in rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

