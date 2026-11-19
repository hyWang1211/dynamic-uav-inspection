from __future__ import annotations

import pytest

from dynamic_uav.config import ExperimentConfig


@pytest.fixture
def tiny_config() -> ExperimentConfig:
    cfg = ExperimentConfig()
    cfg.physics.air_speed = 10.0
    cfg.physics.max_wind_speed = 2.0
    cfg.physics.flight_power = 5.0
    cfg.physics.hover_power = 3.0
    cfg.physics.battery_capacity = 20_000.0
    cfg.physics.normal_service_time = 2.0
    cfg.physics.emergency_service_time = 4.0
    cfg.physics.emergency_window = 8.0
    cfg.physics.charge_time = 3.0
    cfg.decision.task_horizon_hours = 150.0 / 3600.0
    cfg.decision.num_time_grids = 30
    cfg.instance.num_turbines = 4
    cfg.instance.num_uavs = 2
    cfg.instance.layout = "uniform"
    cfg.instance.field_radius = 200.0
    cfg.instance.alert_probability = 0.5
    cfg.instance.mean_wind_speed = 1.0
    cfg.instance.wind_sigma = 0.05
    cfg.model.embedding_dim = 32
    cfg.model.num_heads = 4
    cfg.model.encoder_layers = 1
    cfg.model.decoder_layers = 1
    cfg.model.ff_multiplier = 2
    cfg.training.rollout_episodes = 1
    cfg.training.ppo_epochs = 1
    cfg.training.minibatch_size = 8
    cfg.validate()
    return cfg

