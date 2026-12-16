from dataclasses import replace

import pytest

from dqn_lunar_lander.config import ConfigManager
from dqn_lunar_lander.env.terrain import (
    FlatTerrainStrategy,
    TerrainValidationError,
    TerrainValidator,
)


def test_flat_strategy_builds_clearance_around_both_target_zones():
    config = ConfigManager.load("configs")
    points = tuple((float(x), float(y)) for x, y in zip(range(0, 22, 2), range(11)))
    geometry = FlatTerrainStrategy().build(
        points,
        world_width=20,
        flat_height=3.0,
        config=config.environment,
    )

    TerrainValidator.validate_geometry(geometry)
    assert geometry.vertices[0] == points[0]
    assert geometry.vertices[-1] == points[-1]
    assert geometry.flat_world_bounds[0] < 5.5
    assert geometry.flat_world_bounds[1] > 14.5
    assert geometry.flat_world_bounds[0] < 8
    assert geometry.flat_world_bounds[1] > 12


def test_validator_rejects_an_injected_slope_inside_the_flat_surface():
    config = ConfigManager.load("configs")
    points = tuple((float(x), float(y)) for x, y in zip(range(0, 22, 2), range(11)))
    strategy = FlatTerrainStrategy()
    geometry = strategy.build(
        points,
        world_width=20,
        flat_height=3.0,
        config=config.environment,
    )
    sloped_vertices = list(geometry.vertices)
    flat_start_index = next(
        index
        for index, point in enumerate(sloped_vertices)
        if point[0] == geometry.flat_world_bounds[0]
    )
    sloped_vertices[flat_start_index] = (
        sloped_vertices[flat_start_index][0],
        geometry.flat_height + 0.01,
    )

    with pytest.raises(TerrainValidationError, match="not level"):
        TerrainValidator.validate_geometry(
            replace(geometry, vertices=tuple(sloped_vertices))
        )
