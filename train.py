"""训练分层自回归指针策略。"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from statistics import mean
from typing import Dict, List

import numpy as np
import torch
from tqdm import tqdm, trange

from dynamic_uav.config import load_config
from dynamic_uav.envs import VectorWindFarmEnv, WindFarmEnv, generate_instance
from dynamic_uav.models import build_policy
from dynamic_uav.training import PPOTrainer
from dynamic_uav.utils.runtime import append_jsonl, resolve_device, set_seed, write_json


# 参数解析
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the hierarchical or flat MAPT policy.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", default="runs/v3_default")
    parser.add_argument("--resume", default=None, help="Checkpoint path.")
    parser.add_argument("--updates", type=int, default=None, help="Override training.updates.")
    parser.add_argument(
        "--action-head", choices=("hierarchical", "flat"), help="Override model.action_head.",
    )
    parser.add_argument(
        "--no-tensorboard",
        action="store_true",
        help="Disable TensorBoard event logging.",
    )
    return parser.parse_args()


# 指标求平均
def aggregate_metrics(items: List[Dict[str, float | bool]]) -> Dict[str, float]:
    keys = [
        "rollout_steps",
        "total_travel_time",
        "total_active_field_wait_time",
        "total_lateness",
        "total_normal_delay",
        "objective",
        "reward",
        "decisions",
        "joint_decision_rate",
        "mean_joint_size",
    ]
    result = {key: mean(float(item[key]) for item in items) for key in keys}
    result["truncated_rate"] = mean(float(bool(item["truncated"])) for item in items)
    result["completed_rate"] = mean(float(bool(item["completed"])) for item in items)
    return result


# TensorBoard 标签按用途分组，避免几十条曲线全部挤在同一个面板中。
TENSORBOARD_SCALARS = {
    # 研究目标与回合质量
    "episode/reward": "reward",
    "episode/objective": "objective",
    "episode/travel_time": "total_travel_time",
    "episode/lateness": "total_lateness",
    "episode/normal_task_delay": "total_normal_delay",
    "episode/active_field_wait_time": "total_active_field_wait_time",
    "episode/completed_rate": "completed_rate",
    "episode/truncated_rate": "truncated_rate",
    "episode/decision_grids": "decisions",
    "episode/joint_decision_rate": "joint_decision_rate",
    "episode/mean_joint_size": "mean_joint_size",
    # PPO 优化
    "train/loss": "loss",
    "train/policy_loss": "policy_loss",
    "train/value_loss": "value_loss",
    "train/learning_rate": "learning_rate",
    "train/probability_ratio": "ratio",
    "train/gradient_norm": "grad_norm",
    # 探索程度
    "entropy/total": "entropy",
    "entropy/category": "entropy_category",
    "entropy/emergency_pointer": "entropy_E",
    "entropy/normal_pointer": "entropy_N",
    "entropy/wait_pointer": "entropy_W",
    # 数据规模和性能瓶颈
    "performance/rollout_seconds": "rollout_seconds",
    "performance/ppo_seconds": "ppo_seconds",
    "performance/rollout_grids_per_second": "rollout_grids_per_second",
    "performance/ppo_minibatches_per_second": "ppo_minibatches_per_second",
    "performance/transitions": "transitions",
}


def write_tensorboard_scalars(writer, record: Dict[str, float | int], update: int) -> None:
    """把一轮聚合指标写入 TensorBoard，global_step 统一使用 PPO update。"""
    for tag, record_key in TENSORBOARD_SCALARS.items():
        if record_key in record:
            writer.add_scalar(tag, float(record[record_key]), global_step=update)


def create_summary_writer(log_dir: Path, purge_step: int | None):
    """延迟导入 TensorBoard writer，使 --no-tensorboard 不依赖该可选包。

    直接从 ``writer`` 子模块导入是 PyTorch 类型声明公开的路径，也避免
    Pylance 对 ``torch.utils.tensorboard`` 重导出符号的私有导入告警。
    """
    try:
        from torch.utils.tensorboard.writer import SummaryWriter
    except ImportError as error:  # pragma: no cover - 取决于用户运行环境
        raise RuntimeError(
            "TensorBoard 尚未安装。请执行 `pip install tensorboard` 或 "
            "`pip install -r requirements.txt`；也可临时使用 --no-tensorboard。"
        ) from error
    return SummaryWriter(log_dir=str(log_dir), purge_step=purge_step)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.updates is not None:
        cfg.training.updates = args.updates
    if args.action_head is not None:
        cfg.model.action_head = args.action_head
    set_seed(cfg.training.seed)
    instance_rng = (
        np.random.default_rng(cfg.training.seed) if cfg.instance.rng_mode == "stream" else None
    )
    device = resolve_device(cfg.training.device)
    output = Path(args.output)
    policy = build_policy(cfg).to(device)
    trainer = PPOTrainer(policy, cfg)
    start_update = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        instance_rng_state = checkpoint.get("instance_rng_state")
        if (instance_rng is None) != (instance_rng_state is None):
            raise ValueError("断点的实例采样方式与当前配置不同。请使用原训练的 config.json。")
        if instance_rng is not None:
            instance_rng.bit_generator.state = instance_rng_state
        trainer.load_state_dict(checkpoint["trainer"], load_optimizer=True)
        start_update = int(checkpoint.get("update", 0))

    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "config.json", cfg.to_dict())

    tensorboard_dir = output / "tensorboard"
    writer = None
    if not args.no_tensorboard:
        # 断点续训时隐藏同一目录中 checkpoint 之后可能残留的事件，保证曲线
        # 的 global_step 单调且不会出现两条重叠分支。
        purge_step = start_update + 1 if start_update > 0 else None
        writer = create_summary_writer(tensorboard_dir, purge_step)
        writer.add_text(
            "run/config",
            "```json\n" + json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2) + "\n```",
            global_step=start_update,
        )

    print(
        json.dumps(
            {
                "device": str(device),
                "cuda": torch.cuda.is_available(),
                "parameters": sum(parameter.numel() for parameter in policy.parameters()),
                "start_update": start_update,
                "tensorboard": None if writer is None else str(tensorboard_dir),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    total_updates = cfg.training.updates
    progress = trange(start_update + 1, total_updates + 1, desc="PPO updates", dynamic_ncols=True)
    for update in progress:
        # 并行环境按固定顺序从独立于策略的随机数流取样。旧实验按原公式
        # 派生每个实例的种子，以便续训时继续使用预期的实例序列。
        envs = []
        for episode_idx in range(cfg.training.rollout_episodes):
            if instance_rng is None:
                seed = cfg.training.seed + update * 100_003 + episode_idx
                instance = generate_instance(cfg, seed=seed)
            else:
                instance = generate_instance(cfg, rng=instance_rng)
            envs.append(WindFarmEnv(instance, cfg))
        rollout_started = time.perf_counter()
        rollout_progress = tqdm(
            total=cfg.decision.num_time_grids,
            desc=f"Rollout B={cfg.training.rollout_episodes}",
            leave=False,
            dynamic_ncols=True,
        )

        def update_rollout_progress(completed: int, _total: int) -> None:
            """把绝对完成量转换成 tqdm 所需的增量，并明确返回 None。"""
            rollout_progress.update(completed - rollout_progress.n)

        rollout = trainer.collect_episodes(
            VectorWindFarmEnv(envs),
            progress_callback=update_rollout_progress,
        )
        rollout_progress.close()
        rollout_seconds = time.perf_counter() - rollout_started
        transitions = rollout.transitions
        episode_metrics: List[Dict[str, float | bool]] = rollout.metrics

        # 预热后按总更新数线性衰减；PPO update 内所有 epoch 使用同一学习率。
        if update <= cfg.training.warmup_updates:
            scale = update / max(cfg.training.warmup_updates, 1)
        else:
            denominator = max(total_updates - cfg.training.warmup_updates, 1)
            scale = max(0.0, (total_updates - update) / denominator)
        learning_rate = cfg.training.learning_rate * scale

        # 遍历优化器的所有参数组，把本轮的调度学习率统一写进去
        for group in trainer.optimizer.param_groups:
            group["lr"] = learning_rate

        # 参数更新。原先这里没有任何输出，240 格 rollout 完成后会看起来像
        # “卡住”；现在按实际 optimizer.step 数显示 PPO minibatch 进度。
        ppo_minibatches = cfg.training.ppo_epochs * math.ceil(
            len(transitions) / cfg.training.minibatch_size
        )
        ppo_progress = tqdm(
            total=ppo_minibatches,
            desc="PPO minibatches",
            leave=False,
            dynamic_ncols=True,
        )

        def update_ppo_progress(completed: int, _total: int) -> None:
            """PPO进度回调遵循 Callable[[int, int], None] 接口。"""
            ppo_progress.update(completed - ppo_progress.n)

        ppo_started = time.perf_counter()
        train_metrics = trainer.update(
            transitions,
            progress_callback=update_ppo_progress,
        )
        ppo_progress.close()
        ppo_seconds = time.perf_counter() - ppo_started

        # 指标聚合与记录
        metrics = aggregate_metrics(episode_metrics)
        record = {
            "update": update,
            "learning_rate": learning_rate,
            "transitions": len(transitions),
            "rollout_seconds": rollout_seconds,
            "ppo_seconds": ppo_seconds,
            "rollout_grids_per_second": cfg.decision.num_time_grids
            / max(rollout_seconds, 1.0e-9),
            "ppo_minibatches_per_second": ppo_minibatches
            / max(ppo_seconds, 1.0e-9),
            **train_metrics,
            **metrics,
        }
        append_jsonl(output / "metrics.jsonl", record)
        if writer is not None:
            write_tensorboard_scalars(writer, record, update)
            # log_interval 默认是 1；定期 flush 使浏览器能在训练过程中实时看到曲线。
            if update % cfg.training.log_interval == 0:
                writer.flush()
        progress.set_postfix(
            loss=f"{record['loss']:.3f}",
            obj=f"{record['objective']:.1f}",
            late=f"{record['total_lateness']:.1f}",
            trunc=f"{record['truncated_rate']:.2%}",
        )
        if update % cfg.training.log_interval == 0:
            print(json.dumps(record, ensure_ascii=False), flush=True)
        if update % cfg.training.checkpoint_interval == 0 or update == total_updates:
            payload = {"update": update, "trainer": trainer.state_dict(), "config": cfg.to_dict()}
            if instance_rng is not None:
                payload["instance_rng_state"] = instance_rng.bit_generator.state
            torch.save(payload, output / f"checkpoint_{update:06d}.pt")
            torch.save(payload, output / "latest.pt")

    if writer is not None:
        writer.flush()
        writer.close()


if __name__ == "__main__":
    main()

