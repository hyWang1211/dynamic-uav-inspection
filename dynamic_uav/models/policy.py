"""Transformer 实体编码器与支持分层、平坦动作头的自回归解码器。"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Dict, Generic, List, NamedTuple, Optional, Sequence, Tuple, TypeVar, cast

import numpy as np
import torch
from torch import Tensor, nn
from torch.distributions import Categorical

from dynamic_uav.config import ExperimentConfig
from dynamic_uav.types import (
    Action,
    ActionCategory,
    BatchedPolicyOutput,
    Observation,
    PolicyOutput,
)


class EntityEncoder(nn.Module):
    """没有实体索引位置编码的 Pre-LN Transformer 实体编码器。"""

    def __init__(self, cfg: ExperimentConfig) -> None:
        super().__init__()
        mc = cfg.model
        d = mc.embedding_dim
        self.turbine_projection = nn.Linear(8, d)
        self.uav_projection = nn.Linear(5, d)
        # 全局 token 只保留会随回合状态变化的 6 个量：时间进度、
        # 当前风二维向量和三类任务比例。固定的长期平均风不再作为网络输入。
        self.global_projection = nn.Linear(6, d)
        self.nest_embedding = nn.Parameter(torch.empty(d))
        nn.init.normal_(self.nest_embedding, std=1.0 / math.sqrt(d))
        layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=mc.num_heads,
            dim_feedforward=mc.ff_multiplier * d,
            dropout=mc.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        # Pre-LN 与 PyTorch 的 nested-tensor 快路不兼容，显式关闭可避免无意义警告；
        # 变规模实例仍由每个 observation 的真实序列长度直接支持。
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=mc.encoder_layers, enable_nested_tensor=False
        )
        self.final_norm = nn.LayerNorm(d)

    def forward_batch(
        self, observations: Sequence[Observation], device: torch.device
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """一次编码 B 个固定规模实例，主要计算都在 GPU 批量完成。"""
        if not observations:
            raise ValueError("编码器不能接收空 observation 批次。")
        turbine = torch.as_tensor(
            np.stack([item.turbine_features for item in observations]),
            dtype=torch.float32,
            device=device,
        )
        uav = torch.as_tensor(
            np.stack([item.uav_features for item in observations]),
            dtype=torch.float32,
            device=device,
        )
        glob = torch.as_tensor(
            np.stack([item.global_features for item in observations]),
            dtype=torch.float32,
            device=device,
        )
        batch_size = turbine.shape[0]
        turbine_emb = self.turbine_projection(turbine)
        uav_emb = self.uav_projection(uav)
        global_emb = self.global_projection(glob).unsqueeze(1)
        nest_emb = self.nest_embedding.view(1, 1, -1).expand(batch_size, 1, -1)
        sequence = torch.cat((turbine_emb, uav_emb, nest_emb, global_emb), dim=1)
        encoded = self.final_norm(self.encoder(sequence))
        n, m = turbine.shape[1], uav.shape[1]
        turbine_out = encoded[:, :n]
        uav_out = encoded[:, n : n + m]
        nest_out = encoded[:, n + m]
        global_out = encoded[:, n + m + 1]
        return turbine_out, uav_out, nest_out, global_out, encoded

    def forward(
        self, observation: Observation, device: torch.device
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        return tuple(
            tensor.squeeze(0) for tensor in self.forward_batch([observation], device)
        )  # type: ignore[return-value]


class _CachedMultiHeadAttention(nn.Module):
    """支持显式缓存投影后 K/V 的多头注意力。

    PyTorch ``nn.TransformerDecoder`` 不公开增量 KV-cache。这里单独实现文档
    4.2 节所需的缓存，使第 u 步只投影新增 token；编码器 memory 的 K/V 也只
    在一次联合解码开始时计算一次。
    """

    def __init__(self, embedding_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)
        self.output = nn.Linear(embedding_dim, embedding_dim)
        self.dropout = nn.Dropout(dropout)

    def _split(self, tensor: Tensor) -> Tensor:
        # [B, length, d] -> [B, heads, length, d_head]
        return tensor.reshape(
            tensor.shape[0], tensor.shape[1], self.num_heads, self.head_dim
        ).permute(0, 2, 1, 3)

    def project_kv(self, source: Tensor) -> Tuple[Tensor, Tensor]:
        if source.ndim != 3:
            raise ValueError("KV source 必须是 [B, length, d]。")
        return self._split(self.key(source)), self._split(self.value(source))

    def attend(self, query_source: Tensor, keys: Tensor, values: Tensor) -> Tensor:
        was_vector = query_source.ndim == 2
        if was_vector:
            query_source = query_source.unsqueeze(1)
        queries = self._split(self.query(query_source))
        scores = torch.matmul(queries, keys.transpose(-1, -2)) / math.sqrt(self.head_dim)
        weights = self.dropout(torch.softmax(scores, dim=-1))
        context = torch.matmul(weights, values)
        context = context.permute(0, 2, 1, 3).reshape(
            query_source.shape[0], query_source.shape[1], self.embedding_dim
        )
        result = self.output(context)
        return result.squeeze(1) if was_vector else result


class _IncrementalDecoderLayer(nn.Module):
    """式 (4.4)--(4.6) 的单个 Pre-LN 增量解码层。"""

    def __init__(self, embedding_dim: int, num_heads: int, ff_multiplier: int, dropout: float) -> None:
        super().__init__()
        self.self_norm = nn.LayerNorm(embedding_dim)
        self.cross_norm = nn.LayerNorm(embedding_dim)
        self.ff_norm = nn.LayerNorm(embedding_dim)
        self.self_attention = _CachedMultiHeadAttention(embedding_dim, num_heads, dropout)
        self.cross_attention = _CachedMultiHeadAttention(embedding_dim, num_heads, dropout)
        self.feed_forward = nn.Sequential(
            nn.Linear(embedding_dim, ff_multiplier * embedding_dim),
            nn.GELU(),
            nn.Linear(ff_multiplier * embedding_dim, embedding_dim),
        )

    def initialize_cache(self, memory: Tensor) -> Dict[str, Optional[Tensor]]:
        cross_k, cross_v = self.cross_attention.project_kv(memory)
        return {"self_k": None, "self_v": None, "cross_k": cross_k, "cross_v": cross_v}

    def step(self, token: Tensor, cache: Dict[str, Optional[Tensor]]) -> Tensor:
        normalized = self.self_norm(token)
        new_k, new_v = self.self_attention.project_kv(normalized.unsqueeze(1))
        old_k, old_v = cache["self_k"], cache["self_v"]
        # 缓存形状为 [B, heads, decoded_length, head_dim]，新增 token 应沿
        # decoded_length（dim=2）拼接，不能误拼到 head 维。
        cache["self_k"] = new_k if old_k is None else torch.cat((old_k, new_k), dim=2)
        cache["self_v"] = new_v if old_v is None else torch.cat((old_v, new_v), dim=2)
        self_result = token + self.self_attention.attend(
            normalized, cache["self_k"], cache["self_v"]  # type: ignore[arg-type]
        )
        cross_normalized = self.cross_norm(self_result)
        cross_result = self_result + self.cross_attention.attend(
            cross_normalized,
            cache["cross_k"],  # type: ignore[arg-type]
            cache["cross_v"],  # type: ignore[arg-type]
        )
        return cross_result + self.feed_forward(self.ff_norm(cross_result))


class _IncrementalDecoder(nn.Module):
    def __init__(self, cfg: ExperimentConfig) -> None:
        super().__init__()
        mc = cfg.model
        self.layers = nn.ModuleList(
            [
                _IncrementalDecoderLayer(
                    mc.embedding_dim, mc.num_heads, mc.ff_multiplier, mc.dropout
                )
                for _ in range(mc.decoder_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(mc.embedding_dim)

    def initialize_cache(self, memory: Tensor) -> List[Dict[str, Optional[Tensor]]]:
        # nn.ModuleList 的 PyTorch 类型桩没有保留其中模块的具体类型；运行时
        # 元素始终是 _IncrementalDecoderLayer。显式 cast 只帮助静态检查器，
        # 不会产生运行期开销或改变模块注册关系。
        return [
            cast(_IncrementalDecoderLayer, layer).initialize_cache(memory)
            for layer in self.layers
        ]

    def step(
        self,
        token: Tensor,
        caches: List[Dict[str, Optional[Tensor]]],
    ) -> Tensor:
        for layer, cache in zip(self.layers, caches):
            typed_layer = cast(_IncrementalDecoderLayer, layer)
            token = typed_layer.step(token, cache)
        return self.final_norm(token)


class _DecodedAction(NamedTuple):
    category: Tensor
    parameter: Tensor
    representation: Tensor
    log_prob: Tensor
    entropy: Tensor
    entropy_parts: Dict[str, Tensor]
    replay_valid: Tensor | None


class _ActionMask(NamedTuple):
    emergency: Tensor
    normal: Tensor
    wait: Tensor
    no_action: Tensor


_Candidates = TypeVar("_Candidates")


class _AutoregressivePointerPolicy(nn.Module, ABC, Generic[_Candidates]):
    """两种策略共享的实体编码、增量解码、联合动作和动作嵌入。"""

    action_head: str

    def __init__(self, cfg: ExperimentConfig) -> None:
        super().__init__()
        self.cfg = cfg
        mc = cfg.model
        d = mc.embedding_dim
        self.encoder = EntityEncoder(cfg)

        self.sos = nn.Parameter(torch.empty(d))
        # 第四类只供掩码强制的 NO_ACTION 使用。可决策 UAV 永远不能主动
        # 选择它；忙碌 UAV 的该类别概率恒为 1，因此 log-prob 和熵均为 0。
        self.category_embeddings = nn.Embedding(4, d)
        self.no_action_embedding = nn.Parameter(torch.empty(d))
        self.wait_embeddings = nn.Embedding(len(cfg.decision.wait_slots), d)
        self.wait_duration_projection = nn.Linear(d + 1, d)
        self.input_projection = nn.Linear(3 * d, d)
        self.action_projection = nn.Linear(2 * d, d)
        self.decode_positions = nn.Embedding(cfg.instance.num_uavs, d)

        self.decoder = _IncrementalDecoder(cfg)

        self._initialize_action_head(d)
        self.value_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.scale = math.sqrt(d)
        nn.init.normal_(self.sos, std=1.0 / math.sqrt(d))
        nn.init.normal_(self.no_action_embedding, std=1.0 / math.sqrt(d))

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def _wait_representations_batch(
        self, observations: Sequence[Observation]
    ) -> Tensor:
        """批量构造等待候选，避免为每个环境单独启动小型 CUDA 算子。"""
        batch_size = len(observations)
        num_slots = len(observations[0].wait_slots)
        indices = torch.arange(num_slots, device=self.device)
        learned = self.wait_embeddings(indices).unsqueeze(0).expand(batch_size, -1, -1)
        durations = torch.as_tensor(
            np.stack(
                [
                    item.wait_slots * item.delta_t / item.tau_bar
                    for item in observations
                ]
            ),
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(-1)
        return self.wait_duration_projection(torch.cat((learned, durations), dim=-1))

    @staticmethod
    def _choose_index(distribution: Categorical, deterministic: bool) -> Tensor:
        if deterministic:
            return cast(Tensor, distribution.probs).argmax(dim=-1)
        return distribution.sample()

    @abstractmethod
    def _initialize_action_head(self, embedding_dim: int) -> None:
        """在共享解码器和价值头之间初始化动作头。"""

    @abstractmethod
    def _prepare_action_candidates(
        self, turbine: Tensor, nest: Tensor, waits: Tensor, wait_slots: Tensor
    ) -> _Candidates:
        """在每批网格中准备一次候选表示和投影。"""

    @abstractmethod
    def _decode_action_step(
        self,
        hidden: Tensor,
        candidates: _Candidates,
        mask: _ActionMask,
        batch_indices: Tensor,
        replay: Tensor | None,
        deterministic: bool,
    ) -> _DecodedAction:
        """根据共享掩码选择动作，或复算给定动作的概率。"""

    def forward_batch(
        self,
        observations: Sequence[Observation],
        actions: Optional[Sequence[Sequence[Action]]] = None,
        *,
        deterministic: bool = False,
        critic_only: bool = False,
    ) -> BatchedPolicyOutput:
        """批量编码并联合解码多个环境。

        固定的风机数 N、UAV 数 M 让编码器和增量解码器都使用真正的 GPU
        batch 维。每个环境的动态合法性仍独立维护，避免跨实例目标锁冲突。
        """
        batch_size = len(observations)
        if batch_size == 0:
            raise ValueError("策略不能接收空 observation 批次。")
        replay = None
        if actions is not None:
            if len(actions) != batch_size:
                raise ValueError("教师强制动作的 batch 大小不一致。")
            for observation, item in zip(observations, actions):
                if len(item) != len(observation.decision_order):
                    raise ValueError("教师强制动作长度与固定 UAV 数不一致。")
                if any(action.uav_id != int(uav_id) for action, uav_id in zip(item, observation.decision_order)):
                    raise ValueError("教师强制动作的 UAV 顺序与观测不一致。")
            replay = torch.as_tensor(
                [[(int(action.category), action.parameter) for action in item] for item in actions],
                dtype=torch.long,
                device=self.device,
            )

        turbine, uav, nest, glob, memory = self.encoder.forward_batch(
            observations, self.device
        )
        value: Tensor = self.value_head(glob).squeeze(-1)
        zero_vector = value.new_zeros(batch_size)
        if critic_only:
            return BatchedPolicyOutput(
                [[] for _ in observations], zero_vector, value, zero_vector, {}
            )

        # 一次把所有动态索引和掩码送入 GPU。后续自回归循环只沿固定 UAV
        # 维 M 展开，不再在 batch 维 B 上执行 Python 循环。
        decision_order = torch.as_tensor(
            np.stack([item.decision_order for item in observations]),
            dtype=torch.long,
            device=self.device,
        )
        decision_mask = torch.as_tensor(
            np.stack([item.decision_mask for item in observations]),
            dtype=torch.bool,
            device=self.device,
        )
        e_masks = torch.as_tensor(
            np.stack([item.e_mask for item in observations]),
            dtype=torch.bool,
            device=self.device,
        )
        n_masks = torch.as_tensor(
            np.stack([item.n_mask for item in observations]),
            dtype=torch.bool,
            device=self.device,
        )
        w_masks = torch.as_tensor(
            np.stack([item.w_mask for item in observations]),
            dtype=torch.bool,
            device=self.device,
        )
        times = torch.as_tensor(
            [item.time for item in observations], dtype=torch.float32, device=self.device
        )
        alert_horizons = torch.as_tensor(
            [item.alert_horizon for item in observations],
            dtype=torch.float32,
            device=self.device,
        )
        wait_slots = torch.as_tensor(
            observations[0].wait_slots, dtype=torch.long, device=self.device
        )
        wait_repr = self._wait_representations_batch(observations)
        decoder_caches = self.decoder.initialize_cache(memory)
        temporary_locked = torch.as_tensor(
            np.stack([item.locked_mask for item in observations]),
            dtype=torch.bool,
            device=self.device,
        ).clone()
        joint_log_prob = zero_vector.clone()
        total_entropy = zero_vector.clone()
        entropy_parts: Dict[str, Tensor] = {}
        previous_action = self.sos.unsqueeze(0).expand(batch_size, -1)
        batch_indices = torch.arange(batch_size, device=self.device)
        num_uavs = decision_order.shape[1]
        num_turbines = turbine.shape[1]
        candidates = self._prepare_action_candidates(turbine, nest, wait_repr, wait_slots)
        category_history: List[Tensor] = []
        parameter_history: List[Tensor] = []
        teacher_validity: List[Tensor] = []

        for step in range(num_uavs):
            uav_ids = decision_order[:, step]
            decoder_input = self.input_projection(
                torch.cat((uav[batch_indices, uav_ids], glob, previous_action), dim=-1)
            )
            decoder_input = decoder_input + self.decode_positions.weight[step]
            hidden = self.decoder.step(decoder_input, decoder_caches)

            e_legal = e_masks[:, step] & ~temporary_locked
            n_legal = n_masks[:, step].clone()
            n_legal[:, :-1] &= ~temporary_locked
            w_legal = w_masks[:, step].clone()
            # 告警期结束后，只要仍存在 E/N（含返航）候选，就整体屏蔽 W。
            block_wait = (times >= alert_horizons - 1.0e-9) & (
                e_legal.any(dim=-1) | n_legal.any(dim=-1)
            )
            w_legal &= ~block_wait.unsqueeze(-1)
            decoded = self._decode_action_step(
                hidden,
                candidates,
                _ActionMask(e_legal, n_legal, w_legal, ~decision_mask[:, step]),
                batch_indices,
                None if replay is None else replay[:, step],
                deterministic,
            )
            if decoded.replay_valid is not None:
                teacher_validity.append(decoded.replay_valid)

            # E/N 访问风机时锁定目标。N 返航及 NO_ACTION 的参数为 -1，
            # W 的参数是等待槽数，三者均不会改变风机锁定状态。
            visits_turbine = (decoded.category == int(ActionCategory.E)) | (
                (decoded.category == int(ActionCategory.N)) & (decoded.parameter >= 0)
            )
            lock_update = torch.zeros_like(temporary_locked)
            lock_update.scatter_(
                1,
                decoded.parameter.clamp(min=0, max=num_turbines - 1).unsqueeze(-1),
                visits_turbine.unsqueeze(-1),
            )
            temporary_locked |= lock_update

            joint_log_prob = joint_log_prob + decoded.log_prob
            total_entropy = total_entropy + decoded.entropy
            for key, value_part in decoded.entropy_parts.items():
                entropy_parts[key] = entropy_parts.get(key, zero_vector) + value_part
            previous_action = self.action_projection(
                torch.cat((self.category_embeddings(decoded.category), decoded.representation), dim=-1)
            )
            category_history.append(decoded.category)
            parameter_history.append(decoded.parameter)

        # rollout 只在完成全部 M 个解码步后进行一次 GPU→CPU 拷贝。PPO 教师
        # 强制复算直接复用传入动作，不需要构造新的 Python Action 对象。
        if actions is None:
            action_tensor = torch.stack(
                (
                    decision_order,
                    torch.stack(category_history, dim=1),
                    torch.stack(parameter_history, dim=1),
                ),
                dim=-1,
            ).cpu().tolist()
            result_actions = [
                [
                    Action(
                        int(action_tensor[b][step][0]),
                        ActionCategory(int(action_tensor[b][step][1])),
                        int(action_tensor[b][step][2]),
                    )
                    for step in range(num_uavs)
                ]
                for b in range(batch_size)
            ]
        else:
            # 将 M 个解码步的合法性合并为一次同步检查，而不是每步都让 CPU
            # 等待 CUDA。正常 PPO 数据应始终通过；失败说明重放掩码不一致。
            if not bool(torch.stack(teacher_validity, dim=1).all()):
                raise ValueError("教师强制动作在当前动态掩码下不合法。")
            result_actions = [list(item) for item in actions]

        return BatchedPolicyOutput(
            result_actions, joint_log_prob, value, total_entropy, entropy_parts
        )

    def forward(
        self,
        observation: Observation,
        actions: Optional[Sequence[Action]] = None,
        *,
        deterministic: bool = False,
        critic_only: bool = False,
    ) -> PolicyOutput:
        batched_actions = None if actions is None else [actions]
        output = self.forward_batch(
            [observation],
            actions=batched_actions,
            deterministic=deterministic,
            critic_only=critic_only,
        )
        return PolicyOutput(
            output.actions[0],
            output.log_prob[0],
            output.value[0],
            output.entropy[0],
            {key: value[0] for key, value in output.entropy_parts.items()},
        )

    @torch.inference_mode()
    def act(self, observation: Observation, deterministic: bool = False) -> PolicyOutput:
        """rollout/评估入口；明确关闭梯度但不改变调用方设置的 train/eval 模式。"""
        return self.forward(observation, deterministic=deterministic)

    @torch.inference_mode()
    def act_batch(
        self, observations: Sequence[Observation], deterministic: bool = False
    ) -> BatchedPolicyOutput:
        """向量环境 rollout 入口；整个 observation 批次只做一次网络前向。"""
        return self.forward_batch(observations, deterministic=deterministic)

    def evaluate_actions(self, observation: Observation, actions: Sequence[Action]) -> PolicyOutput:
        """PPO 教师强制复算入口。"""
        return self.forward(observation, actions=actions, deterministic=False)

    def evaluate_actions_batch(
        self,
        observations: Sequence[Observation],
        actions: Sequence[Sequence[Action]],
    ) -> BatchedPolicyOutput:
        """PPO minibatch 的 GPU 批量教师强制复算入口。"""
        return self.forward_batch(observations, actions=actions, deterministic=False)


class _HierarchicalCandidates(NamedTuple):
    nodes: Tensor
    emergency_keys: Tensor
    normal_keys: Tensor
    waits: Tensor
    wait_slots: Tensor


class HierarchicalPointerPolicy(_AutoregressivePointerPolicy[_HierarchicalCandidates]):
    """先选择动作类别，再由对应的类内指针选择目标或等待档位。"""

    action_head = "hierarchical"

    def _initialize_action_head(self, embedding_dim: int) -> None:
        d = embedding_dim
        self.category_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 4))
        self.separate_en_pointers = self.cfg.model.hierarchical_pointer_mode == "separate"
        if self.separate_en_pointers:
            self.emergency_pointer_query = nn.Linear(2 * d, d, bias=False)
            self.emergency_pointer_key = nn.Linear(d, d, bias=False)
            self.normal_pointer_query = nn.Linear(2 * d, d, bias=False)
            self.normal_pointer_key = nn.Linear(d, d, bias=False)
        else:
            # 旧权重使用这两个键名，共享头的优化器参数顺序也按原实现保留。
            self.pointer_query = nn.Linear(2 * d, d, bias=False)
            self.pointer_key = nn.Linear(d, d, bias=False)
        self.wait_query = nn.Linear(d, d, bias=False)

    def _prepare_action_candidates(
        self, turbine: Tensor, nest: Tensor, waits: Tensor, wait_slots: Tensor
    ) -> _HierarchicalCandidates:
        nodes = torch.cat((turbine, nest.unsqueeze(1)), dim=1)
        # 两头从同一组编码读取实体信息。E 键只对应风机，N 键还包含机巢，
        # 用于给返航动作打分。这里一次缓存键，供所有 UAV 的解码步复用。
        if self.separate_en_pointers:
            emergency_keys = self.emergency_pointer_key(turbine)
            normal_keys = self.normal_pointer_key(nodes)
        else:
            emergency_keys = self.pointer_key(turbine)
            nest_key = self.pointer_key(nest).unsqueeze(1)
            normal_keys = torch.cat((emergency_keys, nest_key), dim=1)
        return _HierarchicalCandidates(nodes, emergency_keys, normal_keys, waits, wait_slots)

    @staticmethod
    def _safe_categorical(logits: Tensor, legal: Tensor) -> Categorical:
        """为整批候选构造分布，并给未选类别的空候选行放置零熵占位。

        E/N/W 中只有最终选中的类别会进入联合 log-prob。其他类别可能在某些
        环境没有合法候选；为了仍能整批 softmax，在这些行临时开放第 0 项。
        该占位分布概率为 1、熵为 0，之后会被类别条件 ``where`` 丢弃。
        """
        safe_legal = legal.clone()
        empty = ~safe_legal.any(dim=-1)
        safe_legal[empty, 0] = True
        return Categorical(logits=logits.masked_fill(~safe_legal, -torch.inf))

    def _decode_action_step(
        self,
        hidden: Tensor,
        candidates: _HierarchicalCandidates,
        mask: _ActionMask,
        batch_indices: Tensor,
        replay: Tensor | None,
        deterministic: bool,
    ) -> _DecodedAction:
        nodes, emergency_keys, normal_keys, waits, wait_slots = candidates
        e_legal, n_legal, w_legal, no_action_legal = mask
        num_turbines = nodes.shape[1] - 1
        category_legal = torch.stack(
            (
                e_legal.any(dim=-1),
                n_legal.any(dim=-1),
                w_legal.any(dim=-1),
                no_action_legal,
            ),
            dim=-1,
        )
        category_dist = Categorical(
            logits=self.category_head(hidden).masked_fill(~category_legal, -torch.inf)
        )
        if replay is None:
            category = self._choose_index(category_dist, deterministic)
        else:
            category = replay[:, 0].clamp(min=0, max=int(ActionCategory.NO_ACTION))

        is_emergency = category == int(ActionCategory.E)
        is_normal = category == int(ActionCategory.N)
        is_wait = category == int(ActionCategory.W)
        query_input = torch.cat((hidden, self.category_embeddings(category)), dim=-1)
        # 整批环境一起计算两头的分数。下方的类别条件选择保证每条样本
        # 只有被选中分支的类内 log-prob 和熵参与 PPO 损失。
        if self.separate_en_pointers:
            emergency_query = self.emergency_pointer_query(query_input)
            normal_query = self.normal_pointer_query(query_input)
        else:
            emergency_query = normal_query = self.pointer_query(query_input)
        emergency_logits = torch.einsum("bnd,bd->bn", emergency_keys, emergency_query) / self.scale
        normal_logits = torch.einsum("bnd,bd->bn", normal_keys, normal_query) / self.scale
        wait_logits = torch.einsum("brd,bd->br", waits, self.wait_query(hidden)) / self.scale
        emergency_dist = self._safe_categorical(emergency_logits, e_legal)
        normal_dist = self._safe_categorical(normal_logits, n_legal)
        wait_dist = self._safe_categorical(wait_logits, w_legal)

        replay_valid = None
        if replay is None:
            e_index = self._choose_index(emergency_dist, deterministic)
            n_index = self._choose_index(normal_dist, deterministic)
            w_index = self._choose_index(wait_dist, deterministic)
        else:
            parameter = replay[:, 1]
            e_index = parameter.clamp(min=0, max=num_turbines - 1)
            n_index = torch.where(parameter == -1, num_turbines, e_index)
            wait_matches = parameter.unsqueeze(-1) == wait_slots
            w_index = wait_matches.to(torch.long).argmax(dim=-1)
            turbine_parameter = (parameter >= 0) & (parameter < num_turbines)
            e_valid = turbine_parameter & e_legal[batch_indices, e_index]
            n_valid = (turbine_parameter | (parameter == -1)) & n_legal[batch_indices, n_index]
            w_valid = wait_matches.any(dim=-1) & w_legal[batch_indices, w_index]
            parameter_valid = torch.where(is_emergency, e_valid, parameter == -1)
            parameter_valid = torch.where(is_normal, n_valid, parameter_valid)
            parameter_valid = torch.where(is_wait, w_valid, parameter_valid)
            replay_valid = (
                (category == replay[:, 0]) & category_legal[batch_indices, category] & parameter_valid
            )

        representation = self.no_action_embedding.expand(hidden.shape[0], -1)
        representation = torch.where(is_emergency.unsqueeze(-1), nodes[batch_indices, e_index], representation)
        representation = torch.where(is_normal.unsqueeze(-1), nodes[batch_indices, n_index], representation)
        representation = torch.where(is_wait.unsqueeze(-1), waits[batch_indices, w_index], representation)

        zero = hidden.new_zeros(hidden.shape[0])
        sub_log_prob = torch.where(is_emergency, emergency_dist.log_prob(e_index), zero)
        sub_log_prob = torch.where(is_normal, normal_dist.log_prob(n_index), sub_log_prob)
        sub_log_prob = torch.where(is_wait, wait_dist.log_prob(w_index), sub_log_prob)
        emergency_entropy = torch.where(is_emergency, emergency_dist.entropy(), zero)
        normal_entropy = torch.where(is_normal, normal_dist.entropy(), zero)
        wait_entropy = torch.where(is_wait, wait_dist.entropy(), zero)
        category_entropy = category_dist.entropy()

        parameter = torch.full_like(category, -1)
        parameter = torch.where(is_emergency, e_index, parameter)
        parameter = torch.where(is_normal & (n_index < num_turbines), n_index, parameter)
        parameter = torch.where(is_wait, wait_slots[w_index], parameter)
        return _DecodedAction(
            category,
            parameter,
            representation,
            category_dist.log_prob(category) + sub_log_prob,
            category_entropy + emergency_entropy + normal_entropy + wait_entropy,
            {"category": category_entropy, "E": emergency_entropy, "N": normal_entropy, "W": wait_entropy},
            replay_valid,
        )

