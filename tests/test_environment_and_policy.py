import numpy as np
import pytest
import torch

from dynamic_uav.envs import VectorWindFarmEnv, WindFarmEnv, generate_instance
from dynamic_uav.envs.instance import WindFarmInstance
from dynamic_uav.models import HierarchicalPointerPolicy, build_policy
from dynamic_uav.training import PPOTrainer
from dynamic_uav.types import Action, ActionCategory


def test_time_horizon_and_grid_count_are_fixed_across_instances(tiny_config):
    """不同实例共用 T_max 和 N_max，delta_t 由两者的比值确定。"""
    first = generate_instance(tiny_config, seed=101)
    second = generate_instance(tiny_config, seed=202)
    dc = tiny_config.decision
    expected_horizon = dc.task_horizon_hours * 3600.0
    expected_delta_t = expected_horizon / dc.num_time_grids
    expected_alert_slots = max(1, int(round(dc.alert_horizon_ratio * dc.num_time_grids)))

    for instance in (first, second):
        assert instance.delta_t == expected_delta_t
        assert instance.time_horizon == expected_horizon
        assert instance.alert_horizon == expected_alert_slots * expected_delta_t
        assert instance.max_grid == dc.num_time_grids

        # random 布局直接在给定圆盘内采样，不会生成越过风场半径的坐标。
        radii = np.linalg.norm(instance.turbine_positions, axis=1)
        assert np.all(radii <= tiny_config.instance.field_radius)

    # 不同实例种子必须生成不同坐标；相同种子则应完全可复现。
    assert not np.array_equal(first.turbine_positions, second.turbine_positions)
    repeated = generate_instance(tiny_config, seed=101)
    assert np.array_equal(first.turbine_positions, repeated.turbine_positions)


def test_v3_feature_dimensions(tiny_config):
    instance = generate_instance(tiny_config, seed=11)
    observation = WindFarmEnv(instance, tiny_config).reset()
    assert observation.turbine_features.shape == (4, 8)
    assert observation.uav_features.shape == (2, 5)
    assert observation.global_features.shape == (6,)
    assert observation.decision_order.shape == (2,)
    assert np.allclose(observation.turbine_features[:, 2:7].sum(axis=1), 1.0)


def test_joint_action_has_no_duplicate_target_and_replays(tiny_config):
    torch.manual_seed(3)
    instance = generate_instance(tiny_config, seed=12)
    env = WindFarmEnv(instance, tiny_config)
    observation = env.reset()
    policy = HierarchicalPointerPolicy(tiny_config).eval()
    with torch.no_grad():
        sampled = policy.act(observation, deterministic=False)
        replayed = policy.evaluate_actions(observation, sampled.actions)
    selected = [a.parameter for a in sampled.actions if a.category.name in ("E", "N") and a.parameter >= 0]
    assert len(selected) == len(set(selected))
    assert torch.allclose(sampled.log_prob, replayed.log_prob, atol=1.0e-6)
    _, reward, _, _ = env.step(sampled.actions)
    assert np.isfinite(reward)


def test_incremental_reward_telescopes_to_episode_objective(tiny_config):
    """未截断回合的累计奖励必须严格等于负的归一化最终目标。"""
    instance = generate_instance(tiny_config, seed=21)
    env = WindFarmEnv(instance, tiny_config)
    observation = env.reset()
    done = False
    while not done:
        actions = []
        locked = observation.locked_mask.copy()
        for row, uav_id in enumerate(observation.decision_order):
            if not observation.decision_mask[row]:
                actions.append(Action(int(uav_id), ActionCategory.NO_ACTION, -1))
                continue
            emergency = [i for i in np.flatnonzero(observation.e_mask[row]) if not locked[i]]
            normal = [i for i in np.flatnonzero(observation.n_mask[row, :-1]) if not locked[i]]
            if emergency:
                target = int(emergency[0])
                actions.append(Action(int(uav_id), ActionCategory.E, target))
                locked[target] = True
            elif normal:
                target = int(normal[0])
                actions.append(Action(int(uav_id), ActionCategory.N, target))
                locked[target] = True
            elif observation.n_mask[row, -1]:
                actions.append(Action(int(uav_id), ActionCategory.N, -1))
            else:
                wait_index = int(np.flatnonzero(observation.w_mask[row])[0])
                actions.append(
                    Action(int(uav_id), ActionCategory.W, int(observation.wait_slots[wait_index]))
                )
        observation, _, done, _ = env.step(actions)
    metrics = env.metrics()
    assert not metrics["truncated"]
    expected = -float(metrics["objective"]) / instance.tau_bar
    assert np.isclose(float(metrics["reward"]), expected, atol=1.0e-6)


@pytest.mark.parametrize("action_head", ["hierarchical", "flat"])
def test_wait_reopens_after_previous_uav_locks_last_target(tiny_config, action_head):
    """告警期后，最后一个候选被前序 UAV 选走，后序机巢 UAV 仍有 W。"""
    tiny_config.model.dropout = 0.0
    tiny_config.model.action_head = action_head
    instance = WindFarmInstance(
        turbine_positions=np.array([[50.0, 0.0]]),
        nest_position=np.zeros(2),
        num_uavs=2,
        tau_bar=5.0,
        delta_t=5.0,
        time_horizon=100.0,
        alert_horizon=0.0,
        max_grid=20,
        alert_times=np.array([np.inf]),
        expected_wind=np.zeros(2),
        wind_series=np.zeros((23, 2)),
        seed=42,
    )
    env = WindFarmEnv(instance, tiny_config)
    obs = env.reset()
    policy = build_policy(tiny_config).eval()
    forced = [Action(0, ActionCategory.N, 0), Action(1, ActionCategory.W, 1)]
    with torch.no_grad():
        result = policy.evaluate_actions(obs, forced)
        invalid = [Action(0, ActionCategory.N, 0), Action(1, ActionCategory.N, 0)]
        with pytest.raises(ValueError, match="不合法"):
            policy.evaluate_actions(obs, invalid)
    assert np.isfinite(float(result.log_prob))
    env.step(forced)
    # 第一架 UAV 仍能处理目标；第二架 UAV 已开始一格等待。
    assert env.turbines[0].assigned_uav == 0
    assert env.uavs[1].epsilon == 5.0
    with pytest.raises(ValueError, match="不能等待"):
        other = WindFarmEnv(instance, tiny_config)
        other.reset()
        other.step([Action(0, ActionCategory.W, 1), Action(1, ActionCategory.N, 0)])


def test_only_active_wait_away_from_nest_is_penalized(tiny_config):
    """机巢 W 不计等待成本；风机处 W 按“槽数 * delta_t”一次性计入。"""
    tiny_config.decision.field_wait_weight = 0.25
    # 本测试只隔离验证场外主动等待项；常规任务延迟由下一个测试单独验证。
    tiny_config.decision.normal_delay_weight = 0.0
    instance = WindFarmInstance(
        turbine_positions=np.array([[50.0, 0.0]]),
        nest_position=np.zeros(2),
        num_uavs=1,
        tau_bar=5.0,
        delta_t=5.0,
        time_horizon=200.0,
        # 告警期内允许策略主动等待，便于单独验证奖励项。
        alert_horizon=100.0,
        max_grid=40,
        alert_times=np.array([np.inf]),
        expected_wind=np.zeros(2),
        wind_series=np.zeros((43, 2)),
        seed=91,
    )

    nest_env = WindFarmEnv(instance, tiny_config)
    nest_env.reset()
    _, nest_reward, _, nest_info = nest_env.step([Action(0, ActionCategory.W, 2)])
    assert nest_info["active_field_wait_increment"] == 0.0
    assert nest_env.metrics()["total_active_field_wait_time"] == 0.0
    assert nest_reward == 0.0

    field_env = WindFarmEnv(instance, tiny_config)
    field_env.reset()
    # 构造 UAV 已位于风机处的决策状态；它选择 2 格 W，即 10 秒场外主动悬停。
    field_env.uavs[0].position = instance.turbine_positions[0].copy()
    field_env._last_observation = field_env.observe()
    _, field_reward, _, field_info = field_env.step([Action(0, ActionCategory.W, 2)])

    expected_wait = 2 * instance.delta_t
    expected_reward = -(tiny_config.decision.field_wait_weight * expected_wait) / instance.tau_bar
    assert field_info["active_field_wait_increment"] == expected_wait
    assert field_env.metrics()["total_active_field_wait_time"] == expected_wait
    assert np.isclose(field_reward, expected_reward)


def test_normal_delay_penalizes_free_nest_wait_and_stops_at_alert(tiny_config):
    """机巢等待虽不计场外悬停，但未响应常规任务仍应产生累计延迟成本。"""
    tiny_config.decision.normal_delay_weight = 0.2
    tiny_config.decision.field_wait_weight = 0.0
    instance = WindFarmInstance(
        turbine_positions=np.array([[50.0, 0.0]]),
        nest_position=np.zeros(2),
        num_uavs=1,
        tau_bar=5.0,
        delta_t=5.0,
        time_horizon=50.0,
        alert_horizon=40.0,
        max_grid=10,
        # 告警在网格内部的 t=2 发生，常规等待只能累计 2 秒，而不是整格 5 秒。
        alert_times=np.array([2.0]),
        expected_wind=np.zeros(2),
        wind_series=np.zeros((13, 2)),
        seed=92,
    )
    env = WindFarmEnv(instance, tiny_config)
    env.reset()
    _, reward, _, info = env.step([Action(0, ActionCategory.W, 1)])

    expected_delay = 2.0
    expected_reward = -(
        tiny_config.decision.normal_delay_weight * expected_delay
    ) / instance.tau_bar
    assert info["active_field_wait_increment"] == 0.0
    assert info["normal_delay_increment"] == expected_delay
    assert env.metrics()["total_normal_delay"] == expected_delay
    assert np.isclose(reward, expected_reward)


@pytest.mark.parametrize("action_head", ["hierarchical", "flat"])
def test_busy_uavs_are_forced_to_no_action(tiny_config, action_head):
    """忙碌 UAV 的占位动作必须唯一、零 log-prob，且不能改变原承诺。"""
    instance = generate_instance(tiny_config, seed=123)
    env = WindFarmEnv(instance, tiny_config)
    observation = env.reset()
    # 两架 UAV 都主动等待两格；第一个网格推进后，它们仍处于承诺期。
    waits = [
        Action(int(uav_id), ActionCategory.W, 2)
        for uav_id in observation.decision_order
    ]
    next_observation, _, done, _ = env.step(waits)
    assert not done
    assert not next_observation.decision_mask.any()

    tiny_config.model.action_head = action_head
    policy = build_policy(tiny_config).eval()
    with torch.no_grad():
        output = policy.act(next_observation)
        replayed = policy.evaluate_actions(next_observation, output.actions)
    assert all(action.category == ActionCategory.NO_ACTION for action in output.actions)
    assert float(output.log_prob) == 0.0
    assert float(output.entropy) == 0.0
    assert torch.allclose(output.log_prob, replayed.log_prob, atol=1.0e-7)


@pytest.mark.parametrize("action_head", ["hierarchical", "flat"])
def test_vector_rollout_and_batched_ppo_update(tiny_config, action_head):
    """批量 rollout 固定为 [N_max, B]，并能完成一次 GPU/CPU 批量反传。"""
    tiny_config.decision.task_horizon_hours = 20.0 / 3600.0
    tiny_config.decision.num_time_grids = 4
    tiny_config.training.minibatch_size = 4
    envs = [
        WindFarmEnv(generate_instance(tiny_config, seed=seed), tiny_config)
        for seed in (201, 202)
    ]
    vector_env = VectorWindFarmEnv(envs)
    tiny_config.model.action_head = action_head
    policy = build_policy(tiny_config)
    trainer = PPOTrainer(policy, tiny_config)
    rollout = trainer.collect_episodes(vector_env)

    assert len(rollout.transitions) == 2 * tiny_config.decision.num_time_grids
    assert all(env.grid_index == tiny_config.decision.num_time_grids for env in envs)
    train_metrics = trainer.update(rollout.transitions)
    assert all(np.isfinite(value) for value in train_metrics.values())


@pytest.mark.parametrize("action_head", ["hierarchical", "flat"])
def test_vectorized_decoder_replays_joint_log_probability(tiny_config, action_head):
    """整批 E/N/W 解码必须与教师强制重放得到完全相同的联合概率。"""
    observations = [
        WindFarmEnv(generate_instance(tiny_config, seed=seed), tiny_config).reset()
        for seed in (301, 302, 303)
    ]
    tiny_config.model.action_head = action_head
    policy = build_policy(tiny_config).eval()
    with torch.no_grad():
        sampled = policy.act_batch(observations)
        replayed = policy.evaluate_actions_batch(observations, sampled.actions)
    assert torch.allclose(sampled.log_prob, replayed.log_prob, atol=1.0e-6)

