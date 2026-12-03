"""单一共享指针动作头，用于平坦策略消融。"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.distributions import Categorical

from dynamic_uav.types import ActionCategory

from .policy import _ActionMask, _AutoregressivePointerPolicy, _DecodedAction


class _FlatCandidates(NamedTuple):
    representations: Tensor
    keys: Tensor
    parameters: Tensor
    fixed_categories: Tensor


class FlatPointerPolicy(_AutoregressivePointerPolicy[_FlatCandidates]):
    """对所有合法的具体动作统一打分和归一化。"""

    action_head = "flat"

    def _initialize_action_head(self, embedding_dim: int) -> None:
        self.pointer_query = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.pointer_key = nn.Linear(embedding_dim, embedding_dim, bias=False)

    def _prepare_action_candidates(
        self, turbine: Tensor, nest: Tensor, waits: Tensor, wait_slots: Tensor
    ) -> _FlatCandidates:
        """候选顺序固定为风机、机巢、等待档位、NO_ACTION，每批只投影一次。"""
        nodes = torch.cat((turbine, nest.unsqueeze(1)), dim=1)
        no_action = self.no_action_embedding.view(1, 1, -1).expand(nodes.shape[0], 1, -1)
        representations = torch.cat((nodes, waits, no_action), dim=1)
        placeholder = wait_slots.new_full((1,), -1)
        parameters = torch.cat(
            (
                torch.arange(nodes.shape[1] - 1, device=wait_slots.device),
                placeholder,  # N(机巢)
                wait_slots,
                placeholder,  # NO_ACTION
            )
        )
        fixed_categories = wait_slots.new_tensor(
            [int(ActionCategory.N)]
            + [int(ActionCategory.W)] * wait_slots.numel()
            + [int(ActionCategory.NO_ACTION)]
        )
        return _FlatCandidates(
            representations, self.pointer_key(representations), parameters, fixed_categories
        )

    def _decode_action_step(
        self,
        hidden: Tensor,
        candidates: _FlatCandidates,
        mask: _ActionMask,
        batch_indices: Tensor,
        replay: Tensor | None,
        deterministic: bool,
    ) -> _DecodedAction:
        e_legal, n_legal, w_legal, no_action_legal = mask
        # 每台风机只有一个槽位。E/N 标签由当前合法掩码确定；选中后才用于
        # 构造环境动作和下一步的动作嵌入。所有候选共用一个查询和键投影。
        turbine_categories = torch.where(e_legal, int(ActionCategory.E), int(ActionCategory.N))
        categories = torch.cat(
            (turbine_categories, candidates.fixed_categories.expand(hidden.shape[0], -1)), dim=1
        )
        legal = torch.cat(
            (
                e_legal | n_legal[:, :-1],
                n_legal[:, -1:],
                w_legal,
                no_action_legal.unsqueeze(-1),
            ),
            dim=1,
        )
        query = self.pointer_query(hidden)
        logits = torch.einsum("bad,bd->ba", candidates.keys, query) / self.scale
        distribution = Categorical(logits=logits.masked_fill(~legal, -torch.inf))

        replay_valid = None
        if replay is None:
            index = self._choose_index(distribution, deterministic)
        else:
            # 同时匹配类别和参数，以区分返航与 NO_ACTION 的 -1，也能拒绝
            # 已升级为紧急任务的风机被按 N 类重放。掩码仍含本步临时锁定。
            matches = (
                (categories == replay[:, :1])
                & (candidates.parameters == replay[:, 1:2])
                & legal
            )
            index = matches.to(torch.long).argmax(dim=-1)
            replay_valid = matches.any(dim=-1)

        return _DecodedAction(
            categories[batch_indices, index],
            candidates.parameters[index],
            candidates.representations[batch_indices, index],
            distribution.log_prob(index),
            distribution.entropy(),
            {},
            replay_valid,
        )
