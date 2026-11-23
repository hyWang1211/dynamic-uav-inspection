"""评估已训练模型，输出逐回合指标和真实飞行路径图。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import torch
from tqdm import tqdm, trange

from dynamic_uav.config import load_config
from dynamic_uav.envs import WindFarmEnv, generate_instance
from dynamic_uav.models import HierarchicalPointerPolicy
from dynamic_uav.training import PPOTrainer
from dynamic_uav.utils.runtime import resolve_device, set_seed
from dynamic_uav.utils.visualization import plot_grid_snapshot, plot_routes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate and plot a v3 policy checkpoint.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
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
def evaluate_episode_with_snapshots(
    policy: HierarchicalPointerPolicy,
    env: WindFarmEnv,
    deterministic: bool,
    snapshot_dir: Path,
    snapshot_dpi: int,
) -> dict[str, float | bool]:
    """评估一个固定网格回合，并在每次动作发出前保存现场快照。"""
    observation = env.reset()
    frame_progress = tqdm(
        total=env.instance.max_grid,
        desc="Rendering episode snapshots",
        leave=False,
        dynamic_ncols=True,
    )
    for grid_step in range(env.instance.max_grid):
        output = policy.act(observation, deterministic=deterministic)
        plot_grid_snapshot(
            env,
            observation,
            output.actions,
            snapshot_dir / f"frame_{grid_step:03d}_grid_{grid_step + 1:03d}.png",
            grid_step=grid_step,
            dpi=snapshot_dpi,
        )
        next_observation, _, done, _ = env.step(output.actions)
        frame_progress.update(1)
        if done:
            break
        if next_observation is None:
            raise RuntimeError("非终止网格缺少下一观测。")
        observation = next_observation
    frame_progress.close()
    if env.grid_index != env.instance.max_grid:
        raise RuntimeError("逐帧评估没有生成完整的固定网格回合。")
    return env.metrics()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg.training.seed + 1_000_000)
    device = resolve_device(cfg.training.device)
    policy = HierarchicalPointerPolicy(cfg).to(device)
    trainer = PPOTrainer(policy, cfg)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    trainer.load_state_dict(checkpoint["trainer"], load_optimizer=False)
    policy.eval()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    episodes = args.episodes or cfg.evaluation.episodes
    if episodes <= 0:
        raise ValueError("评估回合数必须为正。")
    if args.snapshot_episode is not None and not 0 <= args.snapshot_episode < episodes:
        raise ValueError("--snapshot-episode 必须落在 [0, episodes) 范围内。")
    if args.snapshot_dpi <= 0:
        raise ValueError("--snapshot-dpi 必须为正。")
    # YAML 中 deterministic=true 表示贪心解码；命令行 --stochastic 可临时覆盖。
    deterministic = bool(cfg.evaluation.deterministic and not args.stochastic)
    rows = []
    for episode in trange(episodes, desc="Evaluation", dynamic_ncols=True):
        seed = cfg.training.seed + 1_000_000 + episode
        instance = generate_instance(cfg, seed=seed)
        env = WindFarmEnv(instance, cfg)
        if episode == args.snapshot_episode:
            metrics = evaluate_episode_with_snapshots(
                policy,
                env,
                deterministic=deterministic,
                snapshot_dir=output / f"episode_{episode:03d}_frames",
                snapshot_dpi=args.snapshot_dpi,
            )
        else:
            rollout = trainer.collect_episode(env, deterministic=deterministic)
            metrics = rollout.metrics
        row = {"episode": episode, "seed": seed, **metrics}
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
            "reward",
            "joint_decision_rate",
        )
    }
    summary["truncated_rate"] = mean(float(bool(row["truncated"])) for row in rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

