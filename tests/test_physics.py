import numpy as np

from dynamic_uav.envs.physics import ground_speed, travel_time, worst_case_travel_time


def test_ground_speed_bounds_and_zero_leg():
    direction = np.array([1.0, 0.0])
    assert np.isclose(ground_speed(direction, np.array([2.0, 0.0]), 10.0), 12.0)
    assert np.isclose(ground_speed(direction, np.array([-2.0, 0.0]), 10.0), 8.0)
    assert travel_time(np.zeros(2), np.zeros(2), np.zeros(2), 10.0) == 0.0
    assert np.isclose(worst_case_travel_time(np.zeros(2), np.array([80.0, 0.0]), 10.0, 2.0), 10.0)

