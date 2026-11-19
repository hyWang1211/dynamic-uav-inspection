"""同步向量化风场环境。

与 MAPT 的 ``batch_size`` 语义一致，所有子环境共享固定的风机数、UAV 数和
240（或配置值）个网格步。物理事件仍由每个实例独立处理，策略侧则把整批
观测堆叠后一次送入 GPU。这个边界既保留连续事件模型，也避免逐回合网络前向。
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

from dynamic_uav.types import Action, Observation

from .environment import WindFarmEnv


class VectorWindFarmEnv:
    """固定长度、同步推进的一组 ``WindFarmEnv``。"""

    def __init__(self, envs: Sequence[WindFarmEnv]) -> None:
        if not envs:
            raise ValueError("向量环境至少需要一个子环境。")
        self.envs = list(envs)
        first = self.envs[0].instance
        for env in self.envs[1:]:
            instance = env.instance
            if (
                instance.num_turbines != first.num_turbines
                or instance.num_uavs != first.num_uavs
                or instance.max_grid != first.max_grid
            ):
                raise ValueError("向量环境中的实体数量和网格数必须完全相同。")

    @property
    def batch_size(self) -> int:
        return len(self.envs)

    @property
    def episode_length(self) -> int:
        return self.envs[0].instance.max_grid

    def reset(self) -> List[Observation]:
        return [env.reset() for env in self.envs]

    def step(
        self, action_batch: Sequence[Sequence[Action]]
    ) -> Tuple[List[Observation | None], List[float], List[bool], List[Dict[str, float | bool]]]:
        if len(action_batch) != self.batch_size:
            raise ValueError("动作批次大小与并行环境数不一致。")
        observations: List[Observation | None] = []
        rewards: List[float] = []
        dones: List[bool] = []
        infos: List[Dict[str, float | bool]] = []
        for env, actions in zip(self.envs, action_batch):
            observation, reward, done, info = env.step(actions)
            observations.append(observation)
            rewards.append(reward)
            dones.append(done)
            infos.append(info)
        # 固定时域保证所有环境同时结束；若这里失败，说明某个子环境错误地
        # 提前终止，固定 [T, B, ...] rollout 的不变量已被破坏。
        if any(dones) and not all(dones):
            raise RuntimeError("同步向量环境出现不同步终止。")
        return observations, rewards, dones, infos

    def metrics(self) -> List[Dict[str, float | bool]]:
        return [env.metrics() for env in self.envs]
