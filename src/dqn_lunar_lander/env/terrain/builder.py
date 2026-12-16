from itertools import pairwise

import numpy as np
from gymnasium.envs.box2d.lunar_lander import (
    SCALE,
    VIEWPORT_H,
    VIEWPORT_W,
)

from dqn_lunar_lander.config.validator import ProjectConfig
from dqn_lunar_lander.env.contracts import EpisodeContext, TargetSide

from .geometry import (
    TerrainGeometry,
    TerrainValidationError,
    observation_x_to_world,
)
from .strategies.flat import FlatTerrainStrategy
from .validator import TerrainValidator


class TerrainBuilder:
    def __init__(
        self,
        config: ProjectConfig,
        *,
        strategy: FlatTerrainStrategy | None = None,
    ):
        self._config = config
        self._strategy = strategy or FlatTerrainStrategy()

    def apply(self, env, context: EpisodeContext) -> TerrainGeometry:
        base_env = env.unwrapped
        width = VIEWPORT_W / SCALE
        surface_vertices = self._surface_vertices(base_env.sky_polys)
        geometry = self._strategy.build(
            surface_vertices,
            world_width=width,
            flat_height=float(base_env.helipad_y),
            config=self._config.environment,
        )
        TerrainValidator.validate_geometry(geometry)

        fixtures = tuple(base_env.moon.fixtures)
        if not fixtures:
            raise TerrainValidationError("LunarLander is missing its base ground edge")
        for fixture in fixtures[1:]:
            base_env.moon.DestroyFixture(fixture)
        for left, right in pairwise(geometry.vertices):
            base_env.moon.CreateEdgeFixture(
                vertices=[left, right],
                density=0,
                friction=0.1,
            )

        environment = self._config.environment
        base_env.helipad_x1 = observation_x_to_world(
            environment.left_center, width
        )
        base_env.helipad_x2 = observation_x_to_world(
            environment.right_center, width
        )
        base_env.helipad_y = geometry.flat_height
        base_env.sky_polys = self._sky_polygons(geometry)
        TerrainValidator.validate_physics(base_env, geometry)
        self._validate_markers(base_env)
        return geometry

    def render(self, env, context: EpisodeContext, frame):
        base_env = env.unwrapped
        if base_env.render_mode is None:
            return frame

        import pygame

        if base_env.render_mode == "human":
            surface = base_env.surf
        elif base_env.render_mode == "rgb_array":
            surface = pygame.surfarray.make_surface(np.transpose(frame, (1, 0, 2)))
        else:
            return frame

        overlay = pygame.Surface((VIEWPORT_W, VIEWPORT_H), pygame.SRCALPHA)
        ground_y = VIEWPORT_H - round(base_env.helipad_y * SCALE)
        for side, center in (
            (TargetSide.LEFT, self._config.environment.left_center),
            (TargetSide.RIGHT, self._config.environment.right_center),
        ):
            half_width = self._config.environment.zone_width / 2
            left = round(observation_x_to_world(center - half_width, VIEWPORT_W))
            right = round(observation_x_to_world(center + half_width, VIEWPORT_W))
            active = side is context.target_side
            fill = (0, 150, 255, 74) if active else (80, 80, 80, 34)
            border = (0, 100, 220, 220) if active else (70, 70, 70, 160)
            pygame.draw.rect(
                overlay,
                fill,
                (left, ground_y - 8, right - left, 9),
            )
            for edge in (left, right):
                pygame.draw.line(
                    overlay,
                    border,
                    (edge, ground_y - 22),
                    (edge, ground_y + 1),
                    2,
                )
        surface.blit(overlay, (0, 0))

        if base_env.render_mode == "human":
            base_env.screen.blit(surface, (0, 0))
            pygame.display.flip()
            return None
        return np.transpose(pygame.surfarray.array3d(surface), (1, 0, 2))

    @staticmethod
    def _surface_vertices(sky_polys) -> tuple[tuple[float, float], ...]:
        if not sky_polys:
            raise ValueError("LunarLander sky polygons are missing")
        return tuple(
            [(float(poly[0][0]), float(poly[0][1])) for poly in sky_polys]
            + [(float(sky_polys[-1][1][0]), float(sky_polys[-1][1][1]))]
        )

    @staticmethod
    def _sky_polygons(geometry: TerrainGeometry):
        height = VIEWPORT_H / SCALE
        return [
            [left, right, (right[0], height), (left[0], height)]
            for left, right in pairwise(geometry.vertices)
        ]

    def _validate_markers(self, base_env) -> None:
        width = VIEWPORT_W / SCALE
        environment = self._config.environment
        expected = (
            observation_x_to_world(environment.left_center, width),
            observation_x_to_world(environment.right_center, width),
        )
        actual = (base_env.helipad_x1, base_env.helipad_x2)
        if not np.allclose(actual, expected, rtol=0, atol=1e-5):
            raise TerrainValidationError(
                "visual zone markers do not match their assigned centers"
            )
