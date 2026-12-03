import numpy as np
import pytest

from dynamic_uav.config import WindConfig
from dynamic_uav.envs import generate_instance


def test_v42_wind_forecast_and_bounded_disturbance(tiny_config):
    tiny_config.wind = WindConfig()
    tiny_config.physics.air_speed = 15.0
    tiny_config.physics.max_wind_speed = 13.5
    tiny_config.decision.num_time_grids = 24
    tiny_config.validate()

    instance = generate_instance(tiny_config, seed=11)
    repeated = generate_instance(tiny_config, seed=11)
    other = generate_instance(tiny_config, seed=12)
    forecast = instance.forecast_wind_series
    assert forecast is not None
    assert forecast.shape == instance.wind_series.shape == (instance.max_grid + 3, 2)
    np.testing.assert_array_equal(forecast, other.forecast_wind_series)
    np.testing.assert_array_equal(instance.wind_series, repeated.wind_series)
    assert not np.array_equal(instance.wind_series, other.wind_series)

    forecast_speed = np.linalg.norm(forecast, axis=1)
    forecast_direction = np.rad2deg(np.arctan2(forecast[:, 1], forecast[:, 0])) % 360
    quarter_periods = np.arange(0, instance.max_grid + 1, instance.max_grid // 4)
    np.testing.assert_allclose(forecast_speed[quarter_periods], [12, 8, 4, 8, 12])
    np.testing.assert_allclose(forecast_direction[quarter_periods], [180, 210, 180, 150, 180])

    actual = instance.wind_series
    actual_speed = np.linalg.norm(actual, axis=1)
    actual_direction = np.rad2deg(np.arctan2(actual[:, 1], actual[:, 0])) % 360
    assert np.all(np.abs(actual_speed - forecast_speed) <= 1.5 + 1e-12)
    assert np.all(np.abs(actual_direction - forecast_direction) <= 10.0 + 1e-12)
    assert np.max(actual_speed) <= tiny_config.physics.max_wind_speed + 1e-12
    np.testing.assert_array_equal(instance.wind_at(6 * instance.delta_t), actual[6])


def test_v42_wind_requires_a_consistent_physics_upper_bound(tiny_config):
    tiny_config.wind = WindConfig()
    with pytest.raises(ValueError, match="13.5 m/s"):
        tiny_config.validate()
