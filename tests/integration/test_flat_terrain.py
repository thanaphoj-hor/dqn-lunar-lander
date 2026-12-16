from pathlib import Path

import pytest
from gymnasium.envs.box2d.lunar_lander import SCALE, VIEWPORT_H, VIEWPORT_W

from dqn_lunar_lander.config import ConfigManager
from dqn_lunar_lander.env import (
    EnvironmentFactory,
    EpisodeCase,
    RunMode,
    TargetSide,
    TerrainBuilder,
)
from dqn_lunar_lander.env.terrain import TerrainValidator
from dqn_lunar_lander.env.terrain.geometry import observation_x_to_world

ROOT = Path(__file__).resolve().parents[2]


def test_flat_terrain_and_zone_markers_match_for_100_reset_seeds():
    config = ConfigManager.load(ROOT / "configs")
    terrain_builder = TerrainBuilder(config)
    environment = EnvironmentFactory(
        config,
        terrain_builder=terrain_builder,
        seed=42,
    ).create(RunMode.TEST)
    try:
        for seed in range(100):
            _, info = environment.reset(seed=seed)
            base_env = environment.unwrapped
            geometry = environment.get_wrapper_attr("terrain_geometry")
            assert geometry is not None
            TerrainValidator.validate_physics(base_env, geometry)
            assert len(base_env.sky_polys) == len(geometry.vertices) - 1
            assert base_env.helipad_x1 == observation_x_to_world(
                config.environment.left_center, VIEWPORT_W / SCALE
            )
            assert base_env.helipad_x2 == observation_x_to_world(
                config.environment.right_center, VIEWPORT_W / SCALE
            )
            assert info["episode_context"].target_x in (-0.3, 0.3)
            assert geometry.flat_world_bounds[0] < observation_x_to_world(
                -0.45, VIEWPORT_W / SCALE
            )
            assert geometry.flat_world_bounds[1] > observation_x_to_world(
                0.45, VIEWPORT_W / SCALE
            )
    finally:
        environment.close()


@pytest.mark.parametrize(
    ("side", "seed"),
    [(TargetSide.LEFT, 11), (TargetSide.RIGHT, 12)],
)
def test_render_highlights_assigned_zone_and_leaves_center_unmarked(side, seed):
    config = ConfigManager.load(ROOT / "configs")
    environment = EnvironmentFactory(config, seed=3).create(
        RunMode.TEST,
        render_mode="rgb_array",
    )
    try:
        case = EpisodeCase(f"render-{side.value}", side, reset_seed=seed)
        _, info = environment.reset(options={"episode_case": case})
        context = info["episode_context"]
        frame = environment.render()
        assert frame.shape == (VIEWPORT_H, VIEWPORT_W, 3)

        zone_center = round((context.target_x + 1) * VIEWPORT_W / 2)
        ground_y = VIEWPORT_H - round(environment.unwrapped.helipad_y * SCALE)
        highlight = frame[ground_y - 5, zone_center]
        other_side = (
            TargetSide.RIGHT if side is TargetSide.LEFT else TargetSide.LEFT
        )
        other_center = (
            config.environment.right_center
            if other_side is TargetSide.RIGHT
            else config.environment.left_center
        )
        other_x = round((other_center + 1) * VIEWPORT_W / 2)
        inactive = frame[ground_y - 5, other_x]
        center = frame[ground_y - 5, VIEWPORT_W // 2]
        assert highlight[2] > highlight[0]
        assert highlight[2] > 0
        assert highlight[2] > inactive[2]
        assert tuple(center) == (0, 0, 0)
    finally:
        environment.close()
