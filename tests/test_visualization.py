"""评估快照的基本回归测试。"""

from dynamic_uav.envs import WindFarmEnv, generate_instance
from dynamic_uav.models import HierarchicalPointerPolicy
from dynamic_uav.utils.visualization import plot_grid_snapshot


def test_grid_snapshot_is_rendered(tiny_config, tmp_path) -> None:
    instance = generate_instance(tiny_config, seed=909)
    env = WindFarmEnv(instance, tiny_config)
    observation = env.reset()
    policy = HierarchicalPointerPolicy(tiny_config).eval()
    output = policy.act(observation, deterministic=True)
    target = tmp_path / "frame.png"

    plot_grid_snapshot(
        env,
        observation,
        output.actions,
        target,
        grid_step=0,
        dpi=60,
    )

    assert target.is_file()
    assert target.stat().st_size > 0
