import math
from collections.abc import Sequence
from itertools import pairwise

from gymnasium.envs.box2d.lunar_lander import (
    LEG_AWAY,
    LEG_DOWN,
    LEG_H,
    LEG_W,
    VIEWPORT_W,
)

from dqn_lunar_lander.config.schemas.environment import EnvironmentConfig

from ..geometry import (
    Point,
    TerrainGeometry,
    TerrainValidationError,
    observation_x_to_world,
)


class FlatTerrainStrategy:
    def build(
        self,
        surface_vertices: Sequence[Point],
        *,
        world_width: float,
        flat_height: float,
        config: EnvironmentConfig,
    ) -> TerrainGeometry:
        if len(surface_vertices) < 2:
            raise TerrainValidationError("at least two terrain vertices are required")
        if not math.isfinite(world_width) or world_width <= 0:
            raise TerrainValidationError("world width must be positive and finite")
        if not math.isfinite(flat_height):
            raise TerrainValidationError("flat height must be finite")

        original = tuple((float(x), float(y)) for x, y in surface_vertices)
        if any(not math.isfinite(x) or not math.isfinite(y) for x, y in original):
            raise TerrainValidationError("terrain vertices must be finite")
        if any(left[0] >= right[0] for left, right in pairwise(original)):
            raise TerrainValidationError("terrain vertices must have increasing x values")

        clearance = math.hypot(
            LEG_AWAY + LEG_W,
            LEG_DOWN + LEG_H,
        ) / (VIEWPORT_W / 2)
        left_bound = config.left_center - config.zone_width / 2 - clearance
        right_bound = config.right_center + config.zone_width / 2 + clearance
        if left_bound <= -1 or right_bound >= 1:
            raise TerrainValidationError("flat terrain and leg clearance exceed the world")

        flat_start = observation_x_to_world(left_bound, world_width)
        flat_end = observation_x_to_world(right_bound, world_width)
        if not original[0][0] < flat_start < flat_end < original[-1][0]:
            raise TerrainValidationError("flat terrain bounds must lie inside the surface")

        vertices = tuple(
            [point for point in original if point[0] < flat_start]
            + [(flat_start, flat_height), (flat_end, flat_height)]
            + [point for point in original if point[0] > flat_end]
        )
        return TerrainGeometry(
            vertices=vertices,
            flat_world_bounds=(flat_start, flat_end),
            flat_height=flat_height,
            world_width=world_width,
        )
