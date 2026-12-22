"""联合动作 PPO、GAE 和教师强制概率复算。"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import torch
from torch import Tensor, nn

from dynamic_uav.config import ExperimentConfig
from dynamic_uav.envs import VectorWindFarmEnv
from dynamic_uav.envs.environment import WindFarmEnv
from dynamic_uav.models import PointerPolicy
from dynamic_uav.types import Transition

from .value_norm import ValueNorm


@dataclass
class RolloutResult:
    transitions: List[Transition]
    metrics: Dict[str, float | bool]


@dataclass
class BatchedRolloutResult:
    transitions: List[Transition]
    metrics: List[Dict[str, float | bool]]


class PPOTrainer:
    """按方法文档式 (5.2)--(5.5) 更新策略和值函数。"""

    def __init__(self, policy: PointerPolicy, cfg: ExperimentConfig) -> None:
        self.policy = policy
        self.cfg = cfg
        self.optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.training.learning_rate)
        self.value_norm = ValueNorm(beta=cfg.training.valuenorm_beta).to(policy.device)

    @torch.inference_mode()
    def collect_episode(self, env: WindFarmEnv, deterministic: bool = False) -> RolloutResult:
        """单环境兼容入口；内部复用固定网格批量 rollout。"""
        result = self.collect_episodes(VectorWindFarmEnv([env]), deterministic)
        return RolloutResult(result.transitions, result.metrics[0])

    @torch.inference_mode()
    def collect_episodes(
        self,
        vector_env: VectorWindFarmEnv,
        deterministic: bool = False,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> BatchedRolloutResult:
        """同步收集 B 个固定长度回合，并对策略执行 GPU 批量前向。

        每个时间步都存入 buffer，包括所有 UAV 都为 NO_ACTION 的网格。这使
        rollout 的逻辑形状严格为 ``[N_max, B]``，与 MAPT 的 frame buffer 一致。
        """
        self.policy.eval()
        observations = vector_env.reset()
        per_environment: List[List[Transition]] = [
            [] for _ in range(vector_env.batch_size)
        ]
        for grid_step in range(vector_env.episode_length):
            output = self.policy.act_batch(observations, deterministic=deterministic)
            values = self.value_norm.denormalize(output.value)
            # 原实现对每个环境分别调用三次 .item()，B=64 时每个网格产生
            # 192 次 CPU/CUDA 同步。现在一次复制整批统计量。
            rollout_statistics = torch.stack(
                (output.log_prob, output.value, values), dim=-1
            ).cpu().tolist()
            next_observations, rewards, dones, _ = vector_env.step(output.actions)
            for batch_id in range(vector_env.batch_size):
                old_log_prob, old_value_normalized, value = rollout_statistics[batch_id]
                per_environment[batch_id].append(
                    Transition(
                        observation=observations[batch_id],
                        actions=output.actions[batch_id],
                        old_log_prob=float(old_log_prob),
                        old_value_normalized=float(old_value_normalized),
                        value=float(value),
                        reward=float(rewards[batch_id]),
                        done=bool(dones[batch_id]),
                    )
                )
            if progress_callback is not None:
                progress_callback(grid_step + 1, vector_env.episode_length)
            if all(dones):
                break
            observations = [
                item for item in next_observations if item is not None
            ]
            if len(observations) != vector_env.batch_size:
                raise RuntimeError("非终止网格缺少下一观测。")

        transitions: List[Transition] = []
        for episode in per_environment:
            if len(episode) != vector_env.episode_length:
                raise RuntimeError("rollout 长度不等于固定网格数。")
            gae = 0.0
            next_value = 0.0  # 终止或含终止惩罚的截断都不 bootstrap。
            for transition in reversed(episode):
                delta = transition.reward + next_value - transition.value
                gae = delta + self.cfg.training.gae_lambda * gae
                transition.advantage = gae
                transition.return_ = gae + transition.value
                next_value = transition.value
            transitions.extend(episode)
        return BatchedRolloutResult(transitions, vector_env.metrics())

    def update(
        self,
        transitions: Sequence[Transition],
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> Dict[str, float]:
        if not transitions:
            raise ValueError("PPO 更新不能使用空 rollout。")
        tc = self.cfg.training
        device = self.policy.device
        returns = torch.tensor([item.return_ for item in transitions], dtype=torch.float32, device=device)
        advantages = torch.tensor([item.advantage for item in transitions], dtype=torch.float32, device=device)
        advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1.0e-6)
        self.value_norm.update(returns)
        normalized_returns = self.value_norm.normalize(returns)

        # 指标也留在 GPU 累计，避免每个 minibatch 对九个标量逐一 .item()。
        totals = {
            key: torch.zeros((), device=device)
            for key in (
                "loss",
                "policy_loss",
                "value_loss",
                "entropy",
                "ratio",
                "grad_norm",
            )
        }
        update_count = 0
        indices = list(range(len(transitions)))
        minibatches_per_epoch = (
            len(transitions) + tc.minibatch_size - 1
        ) // tc.minibatch_size
        total_minibatches = tc.ppo_epochs * minibatches_per_epoch
        self.policy.train()
        for _ in range(tc.ppo_epochs):
            random.shuffle(indices)
            for start in range(0, len(indices), tc.minibatch_size):
                batch_indices = indices[start : start + tc.minibatch_size]
                output = self.policy.evaluate_actions_batch(
                    [transitions[idx].observation for idx in batch_indices],
                    [transitions[idx].actions for idx in batch_indices],
                )
                log_prob = output.log_prob
                values = output.value
                entropy = output.entropy.mean()
                old_log_prob = torch.tensor(
                    [transitions[idx].old_log_prob for idx in batch_indices],
                    dtype=torch.float32,
                    device=device,
                )
                batch_advantage = advantages[batch_indices]
                ratio = torch.exp(log_prob - old_log_prob)
                surrogate_1 = ratio * batch_advantage
                surrogate_2 = ratio.clamp(1.0 - tc.clip_epsilon, 1.0 + tc.clip_epsilon) * batch_advantage
                policy_loss = -torch.minimum(surrogate_1, surrogate_2).mean()
                value_loss = (values - normalized_returns[batch_indices]).square().mean()
                loss = policy_loss + tc.value_coef * value_loss - tc.entropy_coef * entropy

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(self.policy.parameters(), tc.max_grad_norm)
                self.optimizer.step()

                totals["loss"] += loss.detach()
                totals["policy_loss"] += policy_loss.detach()
                totals["value_loss"] += value_loss.detach()
                totals["entropy"] += entropy.detach()
                totals["ratio"] += ratio.mean().detach()
                totals["grad_norm"] += grad_norm.detach()
                for key, part in output.entropy_parts.items():
                    metric = f"entropy_{key}"
                    if metric not in totals:
                        totals[metric] = torch.zeros((), device=device)
                    totals[metric] += part.mean().detach()
                update_count += 1
                if progress_callback is not None:
                    progress_callback(update_count, total_minibatches)
        denominator = max(update_count, 1)
        return {
            key: float((value / denominator).item())
            for key, value in totals.items()
        }

    def state_dict(self) -> Dict[str, object]:
        return {
            "action_head": self.policy.action_head,
            "hierarchical_pointer_mode": self.cfg.model.hierarchical_pointer_mode,
            "policy": self.policy.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "value_norm": self.value_norm.state_dict(),
        }

    def load_state_dict(self, state: Dict[str, object], load_optimizer: bool = True) -> None:
        saved_head = state.get("action_head", "hierarchical")
        if saved_head != self.policy.action_head:
            raise ValueError(
                f"Checkpoint 的动作头为 {saved_head}，当前配置为 {self.policy.action_head}。"
                "请使用该训练目录中保存的 config.json。"
            )
        saved_mode = state.get("hierarchical_pointer_mode", "shared")
        configured_mode = self.cfg.model.hierarchical_pointer_mode
        if saved_head == "hierarchical" and saved_mode != configured_mode:
            raise ValueError(
                f"Checkpoint 的 E/N 指针模式为 {saved_mode}，当前配置为 {configured_mode}。"
                "请使用该训练目录中保存的 config.json。"
            )
        self.policy.load_state_dict(state["policy"])  # type: ignore[arg-type]
        self.value_norm.load_state_dict(state["value_norm"])  # type: ignore[arg-type]
        if load_optimizer and "optimizer" in state:
            self.optimizer.load_state_dict(state["optimizer"])  # type: ignore[arg-type]

