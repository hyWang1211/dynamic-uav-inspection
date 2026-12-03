import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from dynamic_uav.envs import WindFarmEnv, generate_instance
from dynamic_uav.models import FlatPointerPolicy, build_policy
from dynamic_uav.types import Action, ActionCategory


def test_flat_actions_share_one_softmax(tiny_config):
    tiny_config.model.action_head = "flat"
    instance = replace(
        generate_instance(tiny_config),
        alert_times=np.array([0.0, np.inf, np.inf, np.inf]),
    )
    env = WindFarmEnv(instance, tiny_config)
    env.reset()
    # UAV 0 在场外，返航可选。UAV 1 仍在等待，只能输出 NO_ACTION。
    env.uavs[0].position = instance.turbine_positions[0].copy()
    env.uavs[1].committed = True
    env.uavs[1].epsilon = instance.delta_t
    observation = env.observe()
    policy = build_policy(tiny_config).eval()
    assert isinstance(policy, FlatPointerPolicy)
    assert not hasattr(policy, "category_head")
    assert not hasattr(policy, "wait_query")

    options = [
        Action(0, ActionCategory.E, 0),
        *(Action(0, ActionCategory.N, target) for target in (1, 2, 3)),
        Action(0, ActionCategory.N, -1),
        *(Action(0, ActionCategory.W, slot) for slot in tiny_config.decision.wait_slots),
    ]
    no_action = Action(1, ActionCategory.NO_ACTION, -1)
    with torch.no_grad():
        # 将所有候选分数设为相同。具体动作应各占 1 / 合法候选总数。
        policy.pointer_query.weight.zero_()
        output = policy.evaluate_actions_batch(
            [observation] * len(options), [[action, no_action] for action in options]
        )
        expected = torch.full_like(output.log_prob, -math.log(len(options)))
        torch.testing.assert_close(output.log_prob, expected)
        torch.testing.assert_close(output.entropy, -expected)
        assert not output.entropy_parts
        with pytest.raises(ValueError, match="不合法"):
            policy.evaluate_actions(observation, [Action(0, ActionCategory.N, 0), no_action])
