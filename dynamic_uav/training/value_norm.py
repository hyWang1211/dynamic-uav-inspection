"""回报的去偏指数滑动 ValueNorm。"""

from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor, nn


class ValueNorm(nn.Module):
    # 这三个张量由 register_buffer 注册，随模块迁移设备并写入 checkpoint。
    running_mean: Tensor
    running_mean_sq: Tensor
    debias: Tensor

    def __init__(self, beta: float = 0.999, epsilon: float = 1.0e-5) -> None:
        super().__init__()
        self.beta = beta
        self.epsilon = epsilon
        self.register_buffer("running_mean", torch.tensor(0.0))
        self.register_buffer("running_mean_sq", torch.tensor(0.0))
        self.register_buffer("debias", torch.tensor(0.0))

    @torch.no_grad()
    def update(self, values: Tensor) -> None:
        values = values.detach().to(self.running_mean.device, dtype=torch.float32)
        mean = values.mean()
        mean_sq = values.square().mean()
        self.running_mean.mul_(self.beta).add_(mean * (1.0 - self.beta))
        self.running_mean_sq.mul_(self.beta).add_(mean_sq * (1.0 - self.beta))
        self.debias.mul_(self.beta).add_(1.0 - self.beta)

    def statistics(self) -> Tuple[Tensor, Tensor]:
        denominator = self.debias.clamp_min(self.epsilon)
        mean = self.running_mean / denominator
        variance = (self.running_mean_sq / denominator - mean.square()).clamp_min(1.0e-2)
        return mean, variance

    def normalize(self, values: Tensor) -> Tensor:
        mean, variance = self.statistics()
        return (values - mean) / variance.sqrt()

    def denormalize(self, values: Tensor) -> Tensor:
        mean, variance = self.statistics()
        return values * variance.sqrt() + mean

