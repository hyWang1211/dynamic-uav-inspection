from __future__ import annotations

import numpy as np

from dynamic_uav.envs.environment import WindFarmEnv
from dynamic_uav.envs.instance import WindFarmInstance
from dynamic_uav.types import Action, ActionCategory, TurbineStatus


def _instance(position, alert_time, delta_t=5.0):
    return WindFarmInstance(
        turbine_positions=np.asarray([position], dtype=np.float64),
        nest_position=np.zeros(2, dtype=np.float64),
        num_uavs=1,
        tau_bar=10.0,
        delta_t=delta_t,
        time_horizon=100.0,
        alert_horizon=10.0,
        max_grid=20,
        alert_times=np.asarray([alert_time], dtype=np.float64),
        expected_wind=np.zeros(2, dtype=np.float64),
        wind_series=np.zeros((23, 2), dtype=np.float64),
        seed=1,
    )


def test_r1_alert_upgrades_locked_visit(tiny_config):
    # 距离 100、空速 10，所以 t=0 出发、t=10 到达；t=5 告警属于 R1。
    env = WindFarmEnv(_instance([100.0, 0.0], 5.0), tiny_config)
    env.reset()
    env.step([Action(0, ActionCategory.N, 0)])
    # t=5 时 UAV 仍在飞行，由 NO_ACTION 保持原承诺；随后到达并完成服务。
    env.step([Action(0, ActionCategory.NO_ACTION, -1)])
    env.step([Action(0, ActionCategory.NO_ACTION, -1)])
    turbine = env.turbines[0]
    assert turbine.normal_service_start == 10.0
    assert turbine.alert_response_start == 10.0
    assert turbine.service_end == 14.0
    assert turbine.alert_handled


def test_r2_alert_extends_service_from_original_start(tiny_config):
    # 风机与机巢重合，服务 t=0 开始；t=1 告警发生在 s_N=2 内，结束延至 t=4。
    env = WindFarmEnv(_instance([0.0, 0.0], 1.0), tiny_config)
    env.reset()
    env.step([Action(0, ActionCategory.N, 0)])
    turbine = env.turbines[0]
    assert turbine.alert_response_start == 0.0
    assert turbine.service_end == 4.0
    assert turbine.alert_handled


def test_r3_alert_creates_second_emergency_visit(tiny_config):
    # 常规服务在 t=2 完成，t=3 才告警，因此下一网格 t=5 必须出现 E 候选。
    env = WindFarmEnv(_instance([0.0, 0.0], 3.0), tiny_config)
    env.reset()
    observation, _, done, _ = env.step([Action(0, ActionCategory.N, 0)])
    assert not done
    assert env.turbines[0].status == TurbineStatus.PENDING_EMERGENCY
    assert observation.e_mask[0, 0]
    observation, _, done, _ = env.step([Action(0, ActionCategory.E, 0)])
    # 固定帧回合不会因任务提前完成而提前结束，而是进入 NO_ACTION 吸收态。
    assert not done
    assert env.turbines[0].alert_response_start == 5.0
    assert env.turbines[0].alert_handled

